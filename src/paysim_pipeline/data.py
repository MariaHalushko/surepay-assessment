"""Getting, loading and validating PaySim transaction data."""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
import zipfile
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import pandas as pd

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


def ensure_dataset(path: Path, source_url: str | None) -> Path:
    """Make sure the dataset exists at `path`, downloading it once if needed.

    The file is downloaded to a temporary name and only moved into place when complete,
    so an interrupted download never leaves a half-written CSV that looks valid.
    Zip archives (as served by Kaggle) are unpacked automatically.
    """
    path = Path(path)
    if path.is_file():
        return path
    if not source_url:
        raise FileNotFoundError(
            f"Data file not found: {path}. Place the CSV there or set data.source_url."
        )
    _download(source_url, path)
    return path


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    logger.info("Downloading dataset from %s (one-off, then cached at %s)", url, target)
    request = urllib.request.Request(url, headers={"User-Agent": "paysim-pipeline"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, length=_CHUNK)

    with partial.open("rb") as handle:
        head = handle.read(512)
    if head.startswith(b"PK"):
        _extract_csv_from_zip(partial, target)
        partial.unlink()
    elif head.lstrip().lower().startswith((b"<!doctype html", b"<html")):
        partial.unlink()
        raise DataValidationError(
            "The download returned an HTML page instead of data (link expired or quota hit). "
            f"Download the CSV manually and place it at {target}"
        )
    else:
        partial.replace(target)
    logger.info("Dataset ready at %s (%.0f MB)", target, target.stat().st_size / 1e6)


def _extract_csv_from_zip(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if len(csv_members) != 1:
            raise DataValidationError(
                f"Expected exactly one CSV in the archive, found {csv_members}"
            )
        tmp = target.with_name(target.name + ".unzip")
        with zf.open(csv_members[0]) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=_CHUNK)
        tmp.replace(target)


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
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")

    try:
        header = list(pd.read_csv(path, nrows=0).columns)
    except (ValueError, pd.errors.ParserError) as exc:
        raise DataValidationError(f"Could not read the header of {path}: {exc}") from exc

    required = list(dict.fromkeys([*columns, *([LABEL_COLUMN] if with_label else [])]))
    missing = [c for c in required if c not in header]
    if missing:
        raise DataValidationError(f"Missing required columns in {path}: {missing}")
    wanted = required + [c for c in optional_columns if c in header and c not in required]

    dtypes = {c: _READ_DTYPES.get(c, "string") for c in wanted}
    try:
        df = pd.read_csv(path, usecols=wanted, dtype=dtypes)
    except (ValueError, pd.errors.ParserError) as exc:
        raise DataValidationError(f"Could not parse {path}: {exc}") from exc

    df = df[wanted]  # usecols does not keep our order
    validate_transactions(df, categories=categories, with_label=with_label)
    return _to_compact_dtypes(df, categorical=categories.keys())


def validate_transactions(
    df: pd.DataFrame, *, categories: Mapping[str, Sequence[str]], with_label: bool
) -> None:
    """Check the data against simple, explicit rules. Collects all problems before failing."""
    errors: list[str] = []
    if df.empty:
        errors.append("the file has no rows")

    null_counts = df.isna().sum()
    null_counts = null_counts[null_counts > 0]
    if not null_counts.empty:
        errors.append(f"missing values per column: {null_counts.to_dict()}")

    if "amount" in df.columns and (df["amount"] < 0).any():
        errors.append(f"negative amounts in {int((df['amount'] < 0).sum())} rows")
    if STEP_COLUMN in df.columns and (df[STEP_COLUMN] < 1).any():
        errors.append(f"step < 1 in {int((df[STEP_COLUMN] < 1).sum())} rows")

    for column, allowed in categories.items():
        if column in df.columns:
            unknown = sorted(set(df[column].dropna().unique()) - set(allowed))
            if unknown:
                errors.append(f"unknown values in '{column}': {unknown} (allowed: {list(allowed)})")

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
