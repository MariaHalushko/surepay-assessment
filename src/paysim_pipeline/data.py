"""Getting, loading and validating PaySim transaction data."""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import urllib.request
import zipfile
import zlib
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.dataset import dataset

from paysim_pipeline.config import LABEL_COLUMN, STEP_COLUMN

logger = logging.getLogger(__name__)

# Dtypes used while reading. Nullable types (Int32, Float64, string) let missing values
# reach our validation with a clear message instead of a parser crash.
_READ_DTYPES: dict[str, str] = {
    "step": "Int32",
    "type": "string",
    "amount": "Float64",
    "nameOrig": "string",
    "nameDest": "string",
    "isFraud": "Int8",
}

# Compact dtypes used after validation (6.4M rows: keep memory low).
_FINAL_DTYPES: dict[str, str] = {"step": "int32", "amount": "float64", "isFraud": "int8"}

_CHUNK = 1024 * 1024


class DataValidationError(ValueError):
    """Raised when input data does not match what the pipeline expects."""


# --------------------------------------------------------------------------- download


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_sha256(path: Path) -> str:
    """Fingerprint of a data file, or of a Parquet folder (file names + file contents)."""
    path = Path(path)
    if path.is_file():
        return file_sha256(path)
    digest = hashlib.sha256()
    for file in sorted(path.rglob("*.parquet")):
        digest.update(f"{file.relative_to(path).as_posix()}:{file_sha256(file)}\n".encode())
    return digest.hexdigest()


def ensure_dataset(path: Path, source_url: str | None, sha256: str | None = None) -> Path:
    """Return the dataset at `path`, downloading it once if needed.

    `path` can be a CSV file, a Parquet file, or a folder. A folder is how SageMaker hands
    over an S3 prefix; it must hold Parquet files (as Spark writes them) or exactly one CSV.
    """
    path = Path(path)
    if path.is_dir():
        path = _locate_in_folder(path)
    elif not path.is_file():
        if not source_url:
            raise FileNotFoundError(
                f"Data file not found: {path}. Place the CSV there or set data.source_url."
            )
        _download(source_url, path, sha256)
        return path
    if sha256 and (actual := dataset_sha256(path)) != sha256.lower():
        raise DataValidationError(
            f"SHA-256 mismatch for {path}: expected {sha256}, got {actual}. If the file is "
            "wrong, delete it and run again; for a different dataset set data.sha256=null."
        )
    return path


def _locate_in_folder(folder: Path) -> Path:
    if any(folder.rglob("*.parquet")):
        return folder
    csv_files = sorted(folder.glob("*.csv"))
    if len(csv_files) != 1:
        raise DataValidationError(
            f"{folder} must contain Parquet files or exactly one CSV, "
            f"found {len(csv_files)} CSV files"
        )
    return csv_files[0]


def _download(url: str, target: Path, sha256: str | None) -> None:
    """Download, check, and only then move into place.

    Everything happens in a private temporary folder next to the target, so an interrupted,
    incomplete or wrong download is never cached, and parallel runs don't share a file.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading dataset from %s (one-off, then cached at %s)", url, target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".download-") as tmp:
        raw = Path(tmp) / "raw"
        request = urllib.request.Request(url, headers={"User-Agent": "paysim-pipeline"})
        with urllib.request.urlopen(request, timeout=60) as response, raw.open("wb") as out:
            shutil.copyfileobj(response, out, length=_CHUNK)
            expected_size = response.headers.get("Content-Length")
        # copyfileobj does not notice when the server closes the connection too early.
        if expected_size is not None and raw.stat().st_size != int(expected_size):
            raise DataValidationError(
                f"Incomplete download: got {raw.stat().st_size} of {expected_size} bytes. "
                "Run again to retry."
            )
        csv_file = _unzip(raw, Path(tmp) / "unzipped") if zipfile.is_zipfile(raw) else raw
        _check_is_transactions_csv(csv_file, target)
        if sha256 and (actual := file_sha256(csv_file)) != sha256.lower():
            raise DataValidationError(
                f"SHA-256 mismatch for the download: expected {sha256}, got {actual}. "
                "Nothing was saved."
            )
        csv_file.replace(target)
    logger.info("Dataset ready at %s (%.0f MB)", target, target.stat().st_size / 1e6)


def _check_is_transactions_csv(path: Path, target: Path) -> None:
    """Servers often answer 200 with an error page. Catch that before it is cached."""
    with path.open("rb") as handle:
        head = handle.read(4096).decode("utf-8-sig", errors="replace").lstrip()
    if head.lower().startswith(("<!doctype html", "<html")):
        raise DataValidationError(
            "The download returned an HTML page instead of data (link expired or quota hit). "
            f"Download the CSV manually and place it at {target}"
        )
    header = [name.strip().strip('"') for name in head.partition("\n")[0].split(",")]
    if not {STEP_COLUMN, "amount"} <= set(header):
        raise DataValidationError(
            f"The download is not a PaySim CSV (it starts with {head[:80]!r}). "
            f"Download the CSV manually and place it at {target}"
        )


def _unzip(archive: Path, target: Path) -> Path:
    try:
        with zipfile.ZipFile(archive) as zf:
            members = [
                m
                for m in zf.namelist()
                if m.lower().endswith(".csv") and not m.startswith("__MACOSX/")
            ]
            if len(members) != 1:
                raise DataValidationError(
                    f"Expected exactly one CSV in the archive, found {members}"
                )
            with zf.open(members[0]) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=_CHUNK)
    except (zipfile.BadZipFile, zlib.error) as exc:
        raise DataValidationError(f"The downloaded archive is corrupt: {exc}") from exc
    return target


# --------------------------------------------------------------------------- loading


def load_transactions(
    path: Path,
    *,
    columns: Sequence[str],
    categories: Mapping[str, Sequence[str]],
    with_label: bool,
    optional_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Read only the columns the pipeline needs, validate them and return a compact frame.

    Reading a subset of columns is also a leakage guard: the balance columns are never
    even loaded into memory.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    if path.is_dir():
        path = _locate_in_folder(path)

    try:
        available = _column_names(path)
    except (ValueError, pd.errors.ParserError) as exc:
        raise DataValidationError(f"Could not read the header of {path}: {exc}") from exc

    required = list(dict.fromkeys([*columns, *([LABEL_COLUMN] if with_label else [])]))
    missing = [c for c in required if c not in available]
    if missing:
        raise DataValidationError(f"Missing required columns in {path}: {missing}")
    wanted = required + [c for c in optional_columns if c in available and c not in required]

    dtypes = {c: _READ_DTYPES.get(c, "string") for c in wanted}
    try:
        df = _read(path, wanted, dtypes)
    except (ValueError, TypeError, OverflowError, pd.errors.ParserError) as exc:
        # TypeError: pandas' answer to a fractional or too large value in an integer column.
        raise DataValidationError(f"Could not parse {path}: {exc}") from exc

    df = df[wanted]  # usecols does not keep our order
    validate_transactions(df, categories=categories, with_label=with_label, required=required)
    return _to_compact_dtypes(df, categorical=categories.keys())


def _is_parquet(path: Path) -> bool:
    return path.is_dir() or path.suffix == ".parquet"


def _column_names(path: Path) -> list[str]:
    if _is_parquet(path):
        return list(dataset(path, format="parquet", partitioning="hive").schema.names)
    return list(pd.read_csv(path, nrows=0).columns)


def _read(path: Path, columns: list[str], dtypes: dict[str, str]) -> pd.DataFrame:
    if _is_parquet(path):
        table = dataset(path, format="parquet", partitioning="hive").to_table(columns=columns)
        # Same nullable dtypes as the CSV path, so both go through the same validation.
        return table.to_pandas(ignore_metadata=True).astype(dtypes)
    return pd.read_csv(path, usecols=columns, dtype=dtypes)


def validate_transactions(
    df: pd.DataFrame,
    *,
    categories: Mapping[str, Sequence[str]],
    with_label: bool,
    required: Sequence[str],
) -> None:
    """Check the data against simple, explicit rules. Collects all problems before failing.

    Only `required` columns must be complete: a missing account id does not stop scoring.
    """
    errors: list[str] = []
    if df.empty:
        errors.append("the file has no rows")

    null_counts = df[list(required)].isna().sum()
    null_counts = null_counts[null_counts > 0]
    if not null_counts.empty:
        errors.append(f"missing values per column: {null_counts.to_dict()}")

    if "amount" in df.columns and (df["amount"] < 0).any():
        errors.append(f"negative amounts in {int((df['amount'] < 0).sum())} rows")
    if "amount" in df.columns and (infinite := int(df["amount"].isin([np.inf, -np.inf]).sum())):
        errors.append(f"infinite amounts in {infinite} rows")
    if STEP_COLUMN in df.columns and (df[STEP_COLUMN] < 1).any():
        errors.append(f"step < 1 in {int((df[STEP_COLUMN] < 1).sum())} rows")

    for column, allowed in categories.items():
        if column in df.columns:
            unknown = sorted(set(df[column].dropna().unique()) - set(allowed))
            if unknown:
                more = f" and {len(unknown) - 10} more" if len(unknown) > 10 else ""
                shown = f"{unknown[:10]}{more}"
                errors.append(f"unknown values in '{column}': {shown} (allowed: {list(allowed)})")

    if with_label and LABEL_COLUMN in df.columns:
        values = set(df[LABEL_COLUMN].dropna().unique().tolist())
        if not values <= {0, 1}:
            errors.append(f"label '{LABEL_COLUMN}' must be 0/1, found {sorted(values)}")

    if errors:
        raise DataValidationError("Data validation failed:\n  - " + "\n  - ".join(errors))


def _to_compact_dtypes(df: pd.DataFrame, *, categorical: Collection[str]) -> pd.DataFrame:
    out = df.copy()
    for column in out.columns:
        if column in categorical:
            out[column] = out[column].astype("category")
        elif column in _FINAL_DTYPES:
            out[column] = out[column].astype(_FINAL_DTYPES[column])
    return out
