from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from paysim_pipeline.config import FeatureConfig, ModelConfig, SplitConfig
from paysim_pipeline.data import DataValidationError
from paysim_pipeline.features import build_feature_transformer
from paysim_pipeline.model import build_pipeline
from paysim_pipeline.split import split_data

NOTEBOOK_FEATURES = [
    "amount",
    "hour",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]


def _frame(types: list[str], steps: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {"amount": np.arange(len(types), dtype=float), "step": steps, "type": types}
    )


def test_feature_names_match_the_notebook() -> None:
    transformer = build_feature_transformer(FeatureConfig())
    transformer.fit(_frame(["CASH_IN", "TRANSFER"], [1, 2]))
    assert list(transformer.get_feature_names_out()) == NOTEBOOK_FEATURES


def test_one_hot_columns_are_stable_when_categories_are_missing() -> None:
    # pd.get_dummies would produce only 1 type column here; the pipeline always produces 5.
    out = build_feature_transformer(FeatureConfig()).fit_transform(
        _frame(["PAYMENT", "PAYMENT"], [5, 30])
    )
    assert out.shape == (2, 7)
    assert out[:, 5].tolist() == [1.0, 1.0]  # type_PAYMENT
    assert out[:, [2, 3, 4, 6]].sum() == 0


def test_hour_is_step_modulo_24() -> None:
    out = build_feature_transformer(FeatureConfig()).fit_transform(
        _frame(["DEBIT"] * 3, [1, 24, 49])
    )
    assert out[:, 1].tolist() == [1, 0, 1]


# ----------------------------------------------------------------------------- split


def test_random_split_sizes_and_no_overlap(transactions: pd.DataFrame) -> None:
    splits = split_data(transactions, SplitConfig(), seed=42)
    summary = splits.summary()
    assert sum(s["rows"] for s in summary.values()) == len(transactions)
    assert summary["test"]["rows"] == pytest.approx(0.2 * len(transactions), abs=1)
    train, val, test = (set(p.index) for p in (splits.train, splits.validation, splits.test))
    assert not (train & val) and not (train & test) and not (val & test)


def test_random_split_is_deterministic(transactions: pd.DataFrame) -> None:
    a = split_data(transactions, SplitConfig(), seed=7)
    b = split_data(transactions, SplitConfig(), seed=7)
    assert a.test.index.equals(b.test.index)


def test_time_split_keeps_the_future_out_of_training(transactions: pd.DataFrame) -> None:
    splits = split_data(transactions, SplitConfig(strategy="time"), seed=42)
    assert splits.train["step"].max() < splits.validation["step"].min()
    assert splits.validation["step"].max() < splits.test["step"].min()
    summary = splits.summary()
    assert summary["train"]["steps"][1] < summary["test"]["steps"][0]


def test_empty_split_fails_with_a_clear_error(transactions: pd.DataFrame) -> None:
    # All rows in one hour: a time split cannot put anything before the cut.
    one_hour = transactions.head(100).assign(step=5)
    with pytest.raises(DataValidationError, match="split is empty"):
        split_data(one_hour, SplitConfig(strategy="time"), seed=42)


def test_time_split_sizes_and_summary(transactions: pd.DataFrame) -> None:
    splits = split_data(transactions, SplitConfig(strategy="time"), seed=0)
    summary = splits.summary()
    # Every row lands somewhere: a wrong comparison at the cut would drop a whole hour.
    assert sum(s["rows"] for s in summary.values()) == len(transactions)
    assert summary["test"]["rows"] / len(transactions) == pytest.approx(0.2, abs=0.01)
    assert summary["train"]["positive_rate"] == splits.train["isFraud"].mean()


def test_seed_changes_the_random_split(transactions: pd.DataFrame) -> None:
    a, b = (split_data(transactions, SplitConfig(), seed=seed) for seed in (1, 2))
    assert not a.test.index.equals(b.test.index)


def test_too_few_rows_fail_with_a_clear_error(transactions: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="Cannot split 1 rows"):
        split_data(transactions.head(1), SplitConfig(), seed=0)


# ----------------------------------------------------------------------------- model


def test_config_reaches_the_forest() -> None:
    cfg = ModelConfig(n_estimators=7, max_samples=64, contamination=0.1, n_jobs=1)
    forest = build_pipeline(FeatureConfig(), cfg, seed=3).named_steps["model"].get_params()
    wanted = {**cfg.model_dump(), "random_state": 3}
    assert {k: forest[k] for k in wanted} == wanted


def test_hour_can_be_switched_off() -> None:
    transformer = build_feature_transformer(FeatureConfig(add_hour_of_day=False))
    transformer.fit(_frame(["DEBIT"], [1]))
    assert "hour" not in transformer.get_feature_names_out()


def test_one_hot_order_follows_the_config() -> None:
    features = FeatureConfig(categorical={"type": ("PAYMENT", "DEBIT")})
    transformer = build_feature_transformer(features).fit(_frame(["DEBIT"], [1]))
    assert list(transformer.get_feature_names_out())[-2:] == ["type_PAYMENT", "type_DEBIT"]
