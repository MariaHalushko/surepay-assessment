"""Feature engineering, expressed as a scikit-learn transformer.

Keeping features inside the saved model pipeline means training and scoring always run
exactly the same code, so the two cannot drift apart (training/serving skew).
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from paysim_pipeline.config import STEP_COLUMN, FeatureConfig, check_allowed_features


def step_to_hour(steps: np.ndarray) -> np.ndarray:
    """PaySim `step` is hours since the simulation started, so hour of day = step % 24."""
    return np.asarray(steps) % 24


def _hour_feature_name(_transformer: object, _input_features: object) -> np.ndarray:
    return np.array(["hour"], dtype=object)


def input_columns(features: FeatureConfig) -> list[str]:
    """Raw columns the feature transformer reads, in a stable order."""
    columns = list(features.numeric)
    if features.add_hour_of_day:
        columns.append(STEP_COLUMN)
    columns.extend(features.categorical)
    return list(dict.fromkeys(columns))


def build_feature_transformer(features: FeatureConfig) -> ColumnTransformer:
    """Output column order: numeric, hour, one-hot (same order as the starter notebook)."""
    check_allowed_features(features)
    transformers: list[tuple[str, object, list[str]]] = []
    if features.numeric:
        transformers.append(("numeric", "passthrough", list(features.numeric)))
    if features.add_hour_of_day:
        hour = FunctionTransformer(step_to_hour, feature_names_out=_hour_feature_name)
        transformers.append(("hour", hour, [STEP_COLUMN]))
    for column, categories in features.categorical.items():
        encoder = OneHotEncoder(
            categories=[list(categories)],
            handle_unknown="error",  # unknown values are rejected earlier by data validation
            sparse_output=False,
            dtype=np.float32,
        )
        transformers.append((f"onehot_{column}", encoder, [column]))
    return ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )
