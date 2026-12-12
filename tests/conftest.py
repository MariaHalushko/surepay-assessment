from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from paysim_pipeline.config import PipelineConfig, load_config
from paysim_pipeline.synthetic import make_transactions

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="session")
def transactions() -> pd.DataFrame:
    # 3% fraud so every split has enough fraud cases to tune a threshold on.
    return make_transactions(n_rows=20_000, seed=0, fraud_rate=0.03)


@pytest.fixture(scope="session")
def sample_csv(tmp_path_factory: pytest.TempPathFactory, transactions: pd.DataFrame) -> Path:
    path = tmp_path_factory.mktemp("data") / "sample.csv"
    transactions.to_csv(path, index=False)
    return path


@pytest.fixture
def make_config(sample_csv: Path, tmp_path: Path):
    """Default config pointed at the sample data, small and single-threaded for speed."""

    def _make(*overrides: str) -> PipelineConfig:
        base = [
            f"data.path={sample_csv}",
            "data.source_url=null",
            "data.sha256=null",  # the fake file has its own fingerprint
            f"output.artifacts_dir={tmp_path / 'artifacts'}",
            "model.n_estimators=25",
            "model.n_jobs=1",
        ]
        return load_config(DEFAULT_CONFIG, [*base, *overrides])

    return _make
