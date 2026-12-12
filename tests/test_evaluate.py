from __future__ import annotations

import numpy as np
import pytest

from paysim_pipeline.data import DataValidationError
from paysim_pipeline.evaluate import (
    MIN_POSITIVES_TO_TUNE,
    evaluate,
    select_threshold_alert_rate,
    select_threshold_max_f1,
)


def test_max_f1_threshold_on_a_clear_example() -> None:
    n = MIN_POSITIVES_TO_TUNE
    y = np.array([0] * 100 + [1] * n)
    scores = np.concatenate([np.linspace(0, 0.5, 100), np.linspace(0.8, 0.9, n)])
    selection = select_threshold_max_f1(y, scores)
    assert selection.threshold == pytest.approx(0.8)
    assert selection.f1 == pytest.approx(1.0)


def test_threshold_is_not_tuned_on_too_few_frauds() -> None:
    y = np.array([0] * 100 + [1] * 3)
    with pytest.raises(DataValidationError, match="fraud cases"):
        select_threshold_max_f1(y, np.random.default_rng(0).random(len(y)))


def test_alert_rate_threshold_flags_the_requested_share() -> None:
    scores = np.random.default_rng(0).random(100_000)
    selection = select_threshold_alert_rate(scores, 0.005)
    assert selection.alert_rate == pytest.approx(0.005, abs=1e-4)


def test_evaluate_metrics_are_consistent() -> None:
    y = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.6, 0.7, 0.9, 0.2, 0.4])
    m = evaluate(y, scores, threshold=0.5).metrics
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["alert_rate"] == pytest.approx(0.5)


def test_bootstrap_interval_contains_the_estimate() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(50_000) < 0.01).astype(int)
    scores = rng.random(50_000) + y * 0.5
    m = evaluate(y, scores, threshold=1.0, seed=1).metrics
    low, high = m["bootstrap_95ci"]["f1"]
    assert low < m["f1"] < high


def test_no_frauds_in_test_reports_counts_only() -> None:
    m = evaluate(np.zeros(10), np.arange(10.0), threshold=5).metrics
    assert m["average_precision"] is None
    assert m["alert_rate"] == pytest.approx(0.5)
