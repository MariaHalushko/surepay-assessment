"""Typed pipeline configuration: loaded from YAML, overridable from the command line.

Everything a person chooses (paths, features, split, model settings, seed) lives here.
Things the pipeline learns (the decision threshold) are tuned per run and saved with
the model, unless the config fixes them explicitly.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

LABEL_COLUMN = "isFraud"
STEP_COLUMN = "step"  # hours since the simulation started

# The only raw columns allowed as model inputs (the hour feature is derived from step).
# Everything else is refused: in PaySim the balance columns show the state *after* the
# simulator cancelled fraudulent transactions, so they leak the label; isFraud is the
# label; isFlaggedFraud is the simulator's own rule; the name columns are account ids.
# This guard lives in code on purpose: a config change cannot switch it off.
ALLOWED_FEATURE_COLUMNS: frozenset[str] = frozenset({"amount", "type"})


class ConfigError(ValueError):
    """Raised when the configuration file or an override is invalid."""


class _StrictModel(BaseModel):
    # extra="forbid" turns a typo such as `n_estimator` into an error instead of a silent no-op.
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_StrictModel):
    path: Path
    source_url: str | None = None
    sha256: str | None = None


class FeatureConfig(_StrictModel):
    numeric: list[str] = Field(default_factory=lambda: ["amount"])
    add_hour_of_day: bool = True
    categorical: dict[str, list[str]] = Field(
        default_factory=lambda: {"type": ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]}
    )

    @model_validator(mode="after")
    def _check_features(self) -> FeatureConfig:
        used = set(self.numeric) | set(self.categorical)
        refused = sorted(used - ALLOWED_FEATURE_COLUMNS)
        if refused:
            raise ValueError(
                f"These columns are not allowed as features: {refused}. "
                f"Allowed: {sorted(ALLOWED_FEATURE_COLUMNS)}, plus add_hour_of_day."
            )
        if not used and not self.add_hour_of_day:
            raise ValueError("At least one feature must be configured")
        return self


class SplitConfig(_StrictModel):
    strategy: Literal["random", "time"] = "random"
    test_size: float = Field(default=0.2, gt=0, lt=1)
    validation_size: float = Field(default=0.2, ge=0, lt=1)


class ModelConfig(_StrictModel):
    n_estimators: int = Field(default=100, gt=0)
    max_samples: int | float | Literal["auto"] = "auto"
    contamination: float | Literal["auto"] = 0.005
    n_jobs: int = -1


class ThresholdConfig(_StrictModel):
    strategy: Literal["max_f1", "alert_rate", "fixed"] = "max_f1"
    alert_rate: float | None = Field(default=None, gt=0, lt=1)
    value: float | None = None

    @model_validator(mode="after")
    def _check_value(self) -> ThresholdConfig:
        if self.strategy == "fixed" and self.value is None:
            raise ValueError("threshold.value is required when threshold.strategy is 'fixed'")
        if self.strategy == "alert_rate" and self.alert_rate is None:
            raise ValueError(
                "threshold.alert_rate is required when threshold.strategy is 'alert_rate'"
            )
        return self


class OutputConfig(_StrictModel):
    artifacts_dir: Path = Path("artifacts")


class PipelineConfig(_StrictModel):
    seed: int = 42
    data: DataConfig
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _check_consistency(self) -> PipelineConfig:
        if self.split.validation_size == 0 and self.threshold.strategy != "fixed":
            # max_f1 and alert_rate are tuned on the validation split. Without it, the only
            # data left would be the test set, and tuning there is the leak this pipeline removes.
            raise ValueError(
                "split.validation_size=0 requires threshold.strategy='fixed' "
                "(the threshold must not be tuned on the test set)"
            )
        return self


def apply_override(raw: dict[str, Any], override: str) -> None:
    """Apply one `dotted.key=value` override in place. The value is parsed as YAML."""
    if "=" not in override:
        raise ConfigError(f"Override must look like key=value, got: {override!r}")
    key, value = override.split("=", 1)
    parts = [p for p in key.strip().split(".") if p]
    if not parts:
        raise ConfigError(f"Empty key in override: {override!r}")
    node = raw
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ConfigError(f"Cannot override inside non-mapping key: {key!r}")
    node[parts[-1]] = yaml.safe_load(value)


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> PipelineConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file must contain a mapping: {path}")
    for override in overrides:
        apply_override(raw, override)
    try:
        return PipelineConfig.model_validate(raw)
    except ValueError as exc:  # pydantic.ValidationError is a ValueError
        raise ConfigError(f"Invalid configuration:\n{exc}") from exc
