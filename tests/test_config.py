from __future__ import annotations

import pytest

from paysim_pipeline.config import ConfigError, apply_override, load_config
from tests.conftest import DEFAULT_CONFIG


def test_default_config_loads() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.seed == 42
    assert cfg.features.numeric == ["amount"]
    assert cfg.threshold.strategy == "max_f1"


def test_overrides_are_parsed_as_yaml() -> None:
    raw: dict = {}
    apply_override(raw, "model.n_estimators=200")
    apply_override(raw, "threshold.value=0.12")
    apply_override(raw, "data.sha256=null")
    apply_override(raw, "features.numeric=[amount]")
    assert raw == {
        "model": {"n_estimators": 200},
        "threshold": {"value": 0.12},
        "data": {"sha256": None},
        "features": {"numeric": ["amount"]},
    }


def test_unknown_key_is_rejected() -> None:
    # A typo must fail loudly instead of silently using the default.
    with pytest.raises(ConfigError, match="n_estimator"):
        load_config(DEFAULT_CONFIG, ["model.n_estimator=10"])


def test_malformed_override_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config(DEFAULT_CONFIG, ["model.n_estimators"])


@pytest.mark.parametrize(
    "column", ["oldbalanceOrg", "newbalanceDest", "isFlaggedFraud", "isFraud", "nameOrig", "step"]
)
def test_only_allowed_columns_can_be_features(column: str) -> None:
    # Balance columns leak the label, names are ids, step would leak time: all refused.
    with pytest.raises(ConfigError, match="not allowed as features"):
        load_config(DEFAULT_CONFIG, [f"features.numeric=[amount, {column}]"])


def test_threshold_strategies_need_their_setting() -> None:
    with pytest.raises(ConfigError, match="threshold.value is required"):
        load_config(DEFAULT_CONFIG, ["threshold.strategy=fixed"])
    with pytest.raises(ConfigError, match="threshold.alert_rate is required"):
        load_config(DEFAULT_CONFIG, ["threshold.strategy=alert_rate", "threshold.alert_rate=null"])


def test_no_validation_split_requires_fixed_threshold() -> None:
    # Otherwise the threshold would have to be tuned on the test set.
    with pytest.raises(ConfigError, match="validation_size=0"):
        load_config(DEFAULT_CONFIG, ["split.validation_size=0"])
    cfg = load_config(
        DEFAULT_CONFIG,
        ["split.validation_size=0", "threshold.strategy=fixed", "threshold.value=0.1"],
    )
    assert cfg.split.validation_size == 0
