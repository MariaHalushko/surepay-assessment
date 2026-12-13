from __future__ import annotations

import hashlib
import shutil
import threading
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paysim_pipeline.data import (
    DataValidationError,
    dataset_sha256,
    ensure_dataset,
    file_sha256,
    load_transactions,
)
from paysim_pipeline.synthetic import main as synthetic_main
from paysim_pipeline.synthetic import make_transactions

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
    assert [p.name for p in target.parent.iterdir()] == ["data.csv"]  # no temporary files left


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


@pytest.fixture
def broken_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Promises 1000 bytes, sends fewer, and closes: what a dropped connection looks like."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"step,type,amount,isFraud\n1,DEBIT,5,0\n")

        def log_message(self, *_args: object) -> None:
            pass

    monkeypatch.setenv("no_proxy", "127.0.0.1")  # also works behind a company proxy
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/data.csv"
    server.shutdown()
    server.server_close()


def test_truncated_download_is_refused_and_not_cached(broken_server: str, tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match="Incomplete download"):
        ensure_dataset(tmp_path / "data.csv", broken_server)
    assert list(tmp_path.iterdir()) == []


def test_download_with_wrong_fingerprint_is_not_cached(sample_csv: Path, tmp_path: Path) -> None:
    target = tmp_path / "data.csv"
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        ensure_dataset(target, sample_csv.as_uri(), "f" * 64)
    assert list(tmp_path.iterdir()) == []
    # So the next run can simply try again. Upper-case hashes are fine.
    ensure_dataset(target, sample_csv.as_uri(), file_sha256(sample_csv).upper())
    assert target.is_file()


@pytest.mark.parametrize("content", [b"", b'{"error": "quota"}', b"\xef\xbb\xbf<html></html>"])
def test_error_responses_are_not_cached(content: bytes, tmp_path: Path) -> None:
    source = tmp_path / "response"
    source.write_bytes(content)
    target = tmp_path / "out" / "data.csv"
    with pytest.raises(DataValidationError, match="Download the CSV manually"):
        ensure_dataset(target, source.as_uri())
    assert list(target.parent.iterdir()) == []


def test_zip_ignores_macos_files_but_refuses_two_csvs(sample_csv: Path, tmp_path: Path) -> None:
    archive = tmp_path / "paysim.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(sample_csv, arcname="log.csv")
        zf.writestr("__MACOSX/._log.csv", "junk")
    ensure_dataset(tmp_path / "ok.csv", archive.as_uri())
    assert file_sha256(tmp_path / "ok.csv") == file_sha256(sample_csv)

    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("other.csv", "a,b")
    with pytest.raises(DataValidationError, match="exactly one CSV"):
        ensure_dataset(tmp_path / "two.csv", archive.as_uri())


def test_fingerprint_covers_the_whole_file(tmp_path: Path) -> None:
    content = b"a" * 3_000_000 + b"end"  # longer than one read chunk
    (tmp_path / "f").write_bytes(content)
    assert file_sha256(tmp_path / "f") == hashlib.sha256(content).hexdigest()


# ------------------------------------------------------------------------ row rules


def _load_text(tmp_path: Path, rows: str, header: str = "step,type,amount") -> pd.DataFrame:
    path = tmp_path / "rows.csv"
    path.write_text(f"{header}\n{rows}")
    return _load(path, with_label="isFraud" in header)


def test_zero_amounts_are_valid(tmp_path: Path) -> None:
    assert len(_load_text(tmp_path, "1,DEBIT,0\n")) == 1  # the real file has them


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("0,DEBIT,5\n", "step < 1"),
        ("", "no rows"),
        ("1,DEBIT,inf\n", "infinite amounts in 1 rows"),
        ("1,DEBIT,1e400\n", "infinite amounts in 1 rows"),
        ("1.5,DEBIT,5\n", "Could not parse"),
        (f"{2**40},DEBIT,5\n", "Could not parse"),
    ],
)
def test_bad_rows_are_refused(rows: str, message: str, tmp_path: Path) -> None:
    with pytest.raises(DataValidationError, match=message):
        _load_text(tmp_path, rows)


def test_label_out_of_range_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DataValidationError):
        _load_text(tmp_path, "1,DEBIT,5,300\n", header="step,type,amount,isFraud")


def test_long_lists_of_unknown_types_are_shortened(tmp_path: Path) -> None:
    rows = "".join(f"1,T{i},5\n" for i in range(1000))
    with pytest.raises(DataValidationError, match="and 990 more") as excinfo:
        _load_text(tmp_path, rows)
    assert len(str(excinfo.value)) < 500


def test_missing_account_id_does_not_block_scoring(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text("step,type,amount,nameDest\n1,DEBIT,5,\n")
    df = load_transactions(
        path,
        columns=COLUMNS,
        categories=CATEGORIES,
        with_label=False,
        optional_columns=["nameDest"],
    )
    assert len(df) == 1


# -------------------------------------------------------------------------- Parquet


@pytest.fixture
def parquet_folder(transactions: pd.DataFrame, tmp_path: Path) -> Path:
    """Two part files and a marker file, the way Spark writes a table."""
    folder = tmp_path / "table"
    folder.mkdir()
    half = len(transactions) // 2
    transactions.iloc[:half].to_parquet(folder / "part-00000.parquet", index=False)
    transactions.iloc[half:].to_parquet(folder / "part-00001.parquet", index=False)
    (folder / "_SUCCESS").touch()
    return folder


def test_parquet_folder_gives_the_same_data_as_csv(parquet_folder: Path, sample_csv: Path) -> None:
    pd.testing.assert_frame_equal(_load(parquet_folder), _load(sample_csv))


def test_parquet_goes_through_the_same_validation(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    bad = transactions.head(10).copy()
    bad.loc[0, "amount"] = np.nan
    bad.loc[1, "type"] = "CRYPTO"
    bad.to_parquet(tmp_path / "bad.parquet")
    with pytest.raises(DataValidationError, match="missing values") as excinfo:
        _load(tmp_path / "bad.parquet")
    assert "CRYPTO" in str(excinfo.value)


def test_folder_fingerprint_changes_with_its_content(parquet_folder: Path) -> None:
    before = dataset_sha256(parquet_folder)
    assert before == dataset_sha256(parquet_folder)
    shutil.copy(parquet_folder / "part-00000.parquet", parquet_folder / "part-00002.parquet")
    assert dataset_sha256(parquet_folder) != before  # a file more
    (parquet_folder / "part-00002.parquet").unlink()
    assert dataset_sha256(parquet_folder) == before
    (parquet_folder / "part-00001.parquet").write_bytes(b"changed")
    assert dataset_sha256(parquet_folder) != before  # same names, other content


def test_folder_with_one_csv_is_accepted(sample_csv: Path, tmp_path: Path) -> None:
    (tmp_path / "in").mkdir()
    copy = shutil.copy(sample_csv, tmp_path / "in" / "part.csv")
    assert ensure_dataset(tmp_path / "in", None) == Path(copy)
    shutil.copy(sample_csv, tmp_path / "in" / "second.csv")
    with pytest.raises(DataValidationError, match="exactly one CSV"):
        ensure_dataset(tmp_path / "in", None)


def test_unreadable_header_fails_cleanly(tmp_path: Path) -> None:
    (tmp_path / "empty.csv").touch()
    with pytest.raises(DataValidationError, match="Could not read the header"):
        _load(tmp_path / "empty.csv")


# ------------------------------------------------------------------- synthetic sample


def test_synthetic_data_looks_like_paysim(tmp_path: Path) -> None:
    """Other tests rely on this generator, so its promises are checked too."""
    df = make_transactions(20_000, seed=1, fraud_rate=0.03)
    pd.testing.assert_frame_equal(df, make_transactions(20_000, seed=1, fraud_rate=0.03))
    assert not df.equals(make_transactions(20_000, seed=2, fraud_rate=0.03))
    fraud, normal = df[df["isFraud"] == 1], df[df["isFraud"] == 0]
    assert len(fraud) / len(df) == pytest.approx(0.03, abs=0.005)
    assert set(fraud["type"]) == {"TRANSFER", "CASH_OUT"}
    assert fraud["amount"].median() > 5 * normal["amount"].median()
    assert (fraud["step"] % 24).max() < 6


def test_synthetic_command_writes_the_requested_rows(tmp_path: Path, monkeypatch) -> None:
    for name in ("sample.csv", "sample.parquet"):
        out = tmp_path / name
        monkeypatch.setattr("sys.argv", ["synthetic", "--rows", "123", "--out", str(out)])
        synthetic_main()
        assert len(_load(out)) == 123
