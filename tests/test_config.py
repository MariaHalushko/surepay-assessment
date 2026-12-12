from __future__ import annotations

from pathlib import Path

import pytest

from paysim_pipeline.config import ConfigError, FeatureConfig, apply_override, load_config
from paysim_pipeline.features import build_feature_transformer
from tests.conftest import DEFAULT_CONFIG


def test_default_config_loads() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.seed == 42
    assert cfg.features.numeric == ("amount",)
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


@pytest.mark.parametrize(
    "override",
    [
        "features.categorical={nameOrig: [a]}",  # the guard covers categorical columns too
        "features.numeric=[type]",  # allowed column, wrong kind
        "features.numeric=[amount, amount]",
        "split.test_size=1.5",
        "split.validation_size=-0.1",
        "model.contamination=0.9",
        "model.max_samples=0",
        "model.max_samples=2.5",
        "model.n_jobs=0",
        "seed=-1",
        "data.sha256=abc",
        "features.numeric=[amount",  # not valid YAML
    ],
)
def test_bad_values_fail_before_anything_runs(override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(DEFAULT_CONFIG, [override])


@pytest.mark.parametrize("value", [".nan", ".inf"])
def test_fixed_threshold_must_be_a_real_number(value: str) -> None:
    with pytest.raises(ConfigError):
        load_config(DEFAULT_CONFIG, ["threshold.strategy=fixed", f"threshold.value={value}"])


@pytest.mark.parametrize("value", ["auto", "256", "0.5"])
def test_valid_max_samples_are_accepted(value: str) -> None:
    cfg = load_config(DEFAULT_CONFIG, [f"model.max_samples={value}"])
    assert str(cfg.model.max_samples) == value


def test_alert_rate_also_needs_a_validation_split() -> None:
    with pytest.raises(ConfigError, match="validation_size=0"):
        load_config(DEFAULT_CONFIG, ["split.validation_size=0", "threshold.strategy=alert_rate"])


def test_leakage_guard_also_runs_when_the_model_is_built() -> None:
    # model_copy skips pydantic validation, so this is how Python code could get around it.
    tampered = FeatureConfig().model_copy(update={"numeric": ("amount", "newbalanceOrig")})
    with pytest.raises(ValueError, match="not allowed as features"):
        build_feature_transformer(tampered)


def test_invalid_yaml_file_is_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("a: [1")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(path)


def test_default_config_pins_the_dataset() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.data.sha256 is not None
    assert (cfg.split.test_size, cfg.split.validation_size) == (0.2, 0.2)


def test_config_without_features_or_file_is_refused(tmp_path: Path) -> None:
    nothing = ["features.numeric=[]", "features.categorical={}", "features.add_hour_of_day=false"]
    with pytest.raises(ConfigError, match="At least one feature"):
        load_config(DEFAULT_CONFIG, nothing)
    with pytest.raises(ConfigError, match="Config file not found"):
        load_config(tmp_path / "missing.yaml")


def test_config_cannot_be_changed_after_loading() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    with pytest.raises(ValueError, match="frozen"):
        cfg.seed = 1
