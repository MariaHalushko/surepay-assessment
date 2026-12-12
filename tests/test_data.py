from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from paysim_pipeline.data import (
    DataValidationError,
    ensure_dataset,
    file_sha256,
    load_transactions,
)

CATEGORIES = {"type": ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]}
COLUMNS = ["amount", "step", "type"]


def _write(df: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _load(path: Path, with_label: bool = True) -> pd.DataFrame:
    return load_transactions(path, columns=COLUMNS, categories=CATEGORIES, with_label=with_label)


def test_loads_only_requested_columns(sample_csv: Path) -> None:
    df = _load(sample_csv)
    assert list(df.columns) == [*COLUMNS, "isFraud"]
    # Balance columns are never even read into memory.
    assert not any("balance" in c for c in df.columns)
    assert df["type"].dtype == "category"
    assert df["step"].dtype == "int32"
    assert len(df) == 20_000


def test_missing_column_fails(transactions: pd.DataFrame, tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="Missing required columns"):
        _load(_write(transactions.drop(columns=["amount"]), tmp_path))


def test_all_problems_reported_together(transactions: pd.DataFrame, tmp_path: Path) -> None:
    bad = transactions.head(100).copy()
    bad.loc[0, "type"] = "CRYPTO"
    bad.loc[1, "amount"] = -5.0
    bad.loc[2, "isFraud"] = 3
    bad.loc[3, "step"] = None
    with pytest.raises(DataValidationError) as excinfo:
        _load(_write(bad, tmp_path))
    for expected in ["CRYPTO", "negative amounts", "must be 0/1", "missing values"]:
        assert expected in str(excinfo.value)


def test_unparseable_value_fails_cleanly(transactions: pd.DataFrame, tmp_path: Path) -> None:
    bad = transactions.head(10).astype({"amount": "object"})
    bad.loc[0, "amount"] = "abc"
    with pytest.raises(DataValidationError, match="Could not parse"):
        _load(_write(bad, tmp_path))


def test_scoring_does_not_need_labels(transactions: pd.DataFrame, tmp_path: Path) -> None:
    df = _load(_write(transactions.drop(columns=["isFraud"]), tmp_path), with_label=False)
    assert "isFraud" not in df.columns


# ----------------------------------------------------------------------------- download


def test_existing_file_is_not_downloaded_again(sample_csv: Path) -> None:
    # An unreachable URL proves no download is attempted when the file is present.
    assert ensure_dataset(sample_csv, "http://invalid.invalid/data.csv") == sample_csv


def test_missing_file_without_url_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="source_url"):
        ensure_dataset(tmp_path / "missing.csv", None)


def test_download_plain_csv(sample_csv: Path, tmp_path: Path) -> None:
    target = tmp_path / "downloaded" / "data.csv"
    ensure_dataset(target, sample_csv.as_uri())
    assert file_sha256(target) == file_sha256(sample_csv)
    assert not target.with_name("data.csv.part").exists()


def test_download_zip_is_unpacked(sample_csv: Path, tmp_path: Path) -> None:
    archive = tmp_path / "paysim.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(sample_csv, arcname="PS_log.csv")
    target = tmp_path / "out" / "data.csv"
    ensure_dataset(target, archive.as_uri())
    assert file_sha256(target) == file_sha256(sample_csv)


def test_html_error_page_is_detected(tmp_path: Path) -> None:
    page = tmp_path / "page.html"
    page.write_text("<!DOCTYPE html><html><body>Quota exceeded</body></html>")
    target = tmp_path / "data.csv"
    with pytest.raises(DataValidationError, match="HTML page"):
        ensure_dataset(target, page.as_uri())
    assert not target.exists()
