"""Train / validation / test splitting.

- train: fits the Isolation Forest (labels are never used here)
- validation: tunes the decision threshold
- test: untouched until the final report

The notebook tuned the threshold on the test set and then reported on the same test set,
which makes the reported F1 look better than it really is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from paysim_pipeline.config import LABEL_COLUMN, STEP_COLUMN, SplitConfig
from paysim_pipeline.data import DataValidationError


@dataclass(frozen=True)
class DataSplits:
    train: pd.DataFrame
    validation: pd.DataFrame | None
    test: pd.DataFrame

    def summary(self) -> dict[str, dict[str, Any]]:
        """Rows, fraud rate and step range per split: the fraud rate can differ a lot
        between splits under the time strategy, which changes how metrics compare."""
        parts = {"train": self.train, "validation": self.validation, "test": self.test}
        return {
            name: {
                "rows": len(part),
                "positive_rate": float(part[LABEL_COLUMN].mean()),
                "steps": [int(part[STEP_COLUMN].min()), int(part[STEP_COLUMN].max())],
            }
            for name, part in parts.items()
            if part is not None
        }


def split_data(df: pd.DataFrame, cfg: SplitConfig, *, seed: int) -> DataSplits:
    def cut(part: pd.DataFrame, size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        if cfg.strategy == "time":
            return _time_split(part, size)
        # Same call as the notebook (no stratification): with validation_size=0 the train
        # and test rows are identical to the notebook's.
        try:
            first, second = train_test_split(part, test_size=size, random_state=seed)
        except ValueError as exc:  # too few rows to fill both sides
            raise DataValidationError(f"Cannot split {len(part)} rows: {exc}") from exc
        return first, second

    rest, test = _non_empty(*cut(df, cfg.test_size), names=("train", "test"))
    if cfg.validation_size > 0:
        train, validation = _non_empty(
            *cut(rest, cfg.validation_size), names=("train", "validation")
        )
    else:
        train, validation = rest, None
    return DataSplits(train=train, validation=validation, test=test)


def _non_empty(
    first: pd.DataFrame, second: pd.DataFrame, *, names: tuple[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    for name, part in zip(names, (first, second), strict=True):
        if part.empty:
            raise DataValidationError(
                f"The {name} split is empty; check split sizes and data volume"
            )
    return first, second


def _time_split(df: pd.DataFrame, size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Earlier steps go to the first part, later steps to the second.

    The cut is placed on a step boundary so one hour of data is never split across sides.
    """
    ordered = df.sort_values(STEP_COLUMN, kind="stable")
    cut_index = min(int(len(ordered) * (1 - size)), len(ordered) - 1)
    cutoff_step = ordered[STEP_COLUMN].iloc[cut_index]
    earlier = ordered[ordered[STEP_COLUMN] < cutoff_step]
    later = ordered[ordered[STEP_COLUMN] >= cutoff_step]
    return earlier, later
