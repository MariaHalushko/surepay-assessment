from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from paysim_pipeline import evaluate as evaluate_module
from paysim_pipeline.data import DataValidationError
from paysim_pipeline.evaluate import (
    MIN_POSITIVES_TO_TUNE,
    evaluate,
    save_pr_curve,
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


def test_metrics_against_hand_computed_values() -> None:
    # Precision and recall differ here on purpose, so swapping them cannot go unnoticed.
    y = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0])
    scores = np.arange(10, 0, -1) / 10
    m = evaluate(y, scores, threshold=0.6, baseline_scores=-scores).metrics
    assert m["confusion_matrix"] == {"tp": 2, "fp": 3, "fn": 1, "tn": 4}  # 0.6 itself is flagged
    assert (m["precision"], m["recall"], m["f1"]) == pytest.approx((2 / 5, 2 / 3, 1 / 2))
    average_precision = (1 / 1 + 2 / 3 + 3 / 7) / 3
    assert m["average_precision"] == pytest.approx(average_precision)
    assert m["lift_over_random"] == pytest.approx(average_precision / 0.3)
    assert m["baseline_amount_average_precision"] == pytest.approx((1 / 4 + 2 / 8 + 3 / 10) / 3)
    # The baseline flags the same 5 rows' worth of alerts: the last 5, with 1 fraud among them.
    baseline = m["baseline_amount_at_same_alerts"]
    assert baseline == pytest.approx({"precision": 1 / 5, "recall": 1 / 3, "f1": 1 / 4})


def test_bootstrap_interval_matches_theory() -> None:
    # precision 0.25 +- 1.96*sqrt(.25*.75/400), recall 0.5 +- 1.96*sqrt(.5*.5/200)
    y = np.r_[np.ones(200), np.zeros(9800)]
    scores = np.r_[np.ones(100), np.zeros(100), np.ones(300), np.zeros(9500)]
    ci = evaluate(y, scores, 0.5, seed=1).metrics["bootstrap_95ci"]
    assert ci["precision"] == pytest.approx([0.2076, 0.2924], abs=0.006)
    assert ci["recall"] == pytest.approx([0.4307, 0.5693], abs=0.01)
    assert ci != evaluate(y, scores, 0.5, seed=2).metrics["bootstrap_95ci"]


def test_max_f1_reports_validation_precision_and_recall() -> None:
    n = MIN_POSITIVES_TO_TUNE
    # 4n rows tied at the top, 3n of them fraud; another 3n frauds are ranked last.
    y = np.r_[np.ones(3 * n), np.zeros(n), np.zeros(5000), np.ones(3 * n)]
    scores = np.r_[np.ones(4 * n), np.full(5000, 0.5), np.zeros(3 * n)]
    s = select_threshold_max_f1(y, scores)
    assert (s.threshold, s.precision, s.recall) == pytest.approx((1.0, 0.75, 0.5))


def test_overspent_alert_budget_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    select_threshold_alert_rate(np.random.default_rng(0).random(10_000), 0.01)
    assert not caplog.records
    tied = np.r_[np.ones(100), np.zeros(900)]
    assert select_threshold_alert_rate(tied, 0.005).alert_rate == pytest.approx(0.1)
    assert "share the same score" in caplog.text


def test_pr_curve_has_recall_on_x_and_precision_on_y(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    figures: list[Figure] = []

    def keep_figure(**kwargs: object) -> Figure:
        figures.append(Figure(**kwargs))
        return figures[-1]

    monkeypatch.setattr(evaluate_module, "Figure", keep_figure)
    result = evaluate(np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.5, 0.9]), threshold=0.5)
    save_pr_curve(result, tmp_path / "curve.png")
    x, y = figures[0].axes[0].lines[0].get_data()
    np.testing.assert_array_equal(x, result.recall_curve)
    np.testing.assert_array_equal(y, result.precision_curve)
