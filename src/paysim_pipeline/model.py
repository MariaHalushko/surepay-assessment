"""The model: features + Isolation Forest in one pipeline, plus the decision threshold."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from paysim_pipeline.config import FeatureConfig, ModelConfig
from paysim_pipeline.features import build_feature_transformer


def build_pipeline(features: FeatureConfig, model: ModelConfig, *, seed: int) -> Pipeline:
    forest = IsolationForest(
        n_estimators=model.n_estimators,
        max_samples=model.max_samples,
        contamination=model.contamination,
        n_jobs=model.n_jobs,
        random_state=seed,
    )
    return Pipeline([("features", build_feature_transformer(features)), ("model", forest)])


def anomaly_scores(pipeline: Pipeline, df: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """Higher = more anomalous. IsolationForest's decision_function is the opposite sign.

    The decision function is shifted so that 0 is the forest's own contamination cut-off;
    a threshold of 0.0 therefore reproduces the notebook's `predict()`, apart from rows
    tied exactly at 0 (predict treats those as normal, `flags` treats them as anomalous).
    """
    return -pipeline.decision_function(df[list(columns)])


@dataclass(frozen=True)
class AnomalyModel:
    """Everything needed to score new data, saved and loaded as one object.

    The starter notebook pickled only the forest, so the tuned threshold and the feature
    definitions were lost. Here they travel together.
    """

    pipeline: Pipeline
    threshold: float
    input_columns: tuple[str, ...]
    categories: dict[str, list[str]]
    feature_names: tuple[str, ...]

    def anomaly_scores(self, df: pd.DataFrame) -> np.ndarray:
        return anomaly_scores(self.pipeline, df, self.input_columns)

    def flags(self, scores: np.ndarray) -> np.ndarray:
        """1 = flagged, 0 = normal. Same rule as the evaluation: score >= threshold."""
        return (np.asarray(scores) >= self.threshold).astype(np.int8)
