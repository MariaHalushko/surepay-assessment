"""Threshold selection and evaluation against ground-truth labels."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from paysim_pipeline.data import DataValidationError

logger = logging.getLogger(__name__)

# Below this many fraud cases in the validation split, a max-F1 threshold is mostly noise.
MIN_POSITIVES_TO_TUNE = 30
BOOTSTRAP_SAMPLES = 1000


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    strategy: str
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    alert_rate: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "strategy": self.strategy,
            "validation_precision": self.precision,
            "validation_recall": self.recall,
            "validation_f1": self.f1,
            "validation_alert_rate": self.alert_rate,
        }


def select_threshold_max_f1(y_true: np.ndarray, scores: np.ndarray) -> ThresholdSelection:
    """Pick the score threshold with the best F1. Same rule as the notebook, applied to
    the validation split instead of the test split."""
    y_true = np.asarray(y_true)
    if y_true.sum() < MIN_POSITIVES_TO_TUNE:
        raise DataValidationError(
            f"The validation split has {int(y_true.sum())} fraud cases; at least "
            f"{MIN_POSITIVES_TO_TUNE} are needed to tune the threshold. Use more data, "
            "threshold.strategy=alert_rate (needs no labels) or threshold.strategy=fixed."
        )
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.nan_to_num(2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]))
    best = int(np.argmax(f1))
    return ThresholdSelection(
        threshold=float(thresholds[best]),
        strategy="max_f1",
        precision=float(precision[best]),
        recall=float(recall[best]),
        f1=float(f1[best]),
    )


def select_threshold_alert_rate(scores: np.ndarray, alert_rate: float) -> ThresholdSelection:
    """Flag the top `alert_rate` share of validation payments: an alert budget.

    Needs no labels, so it can be re-set on fresh traffic at any time. This is how a fraud
    team usually runs a model: from how many alerts the analysts can review.
    """
    threshold = float(np.quantile(scores, 1 - alert_rate))
    achieved = float((np.asarray(scores) >= threshold).mean())
    if achieved > 2 * alert_rate:
        logger.warning(
            "Alert budget is %.4f%% but %.4f%% of validation rows are flagged: many rows "
            "share the same score",
            100 * alert_rate,
            100 * achieved,
        )
    return ThresholdSelection(threshold=threshold, strategy="alert_rate", alert_rate=achieved)


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, Any]
    precision_curve: np.ndarray | None
    recall_curve: np.ndarray | None


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    baseline_scores: np.ndarray | None = None,
    seed: int = 0,
) -> EvaluationResult:
    y_true = np.asarray(y_true)
    flagged = np.asarray(scores) >= threshold
    tp = int((flagged & (y_true == 1)).sum())
    fp = int((flagged & (y_true == 0)).sum())
    fn = int((~flagged & (y_true == 1)).sum())
    tn = int((~flagged & (y_true == 0)).sum())
    positives = tp + fn
    positive_rate = positives / len(y_true)

    metrics: dict[str, Any] = {
        "n_rows": int(len(y_true)),
        "n_positive": positives,
        "positive_rate": positive_rate,
        "threshold": float(threshold),
        "alert_rate": float(flagged.mean()),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        **_rates(tp, fp, fn),
    }
    if positives == 0:  # nothing to rank against: report counts only
        return EvaluationResult({**metrics, "average_precision": None}, None, None)

    precision_curve, recall_curve, _ = precision_recall_curve(y_true, scores)
    average_precision = float(average_precision_score(y_true, scores))
    metrics.update(
        # Headline ranking metric. lift = how many times better than a random ranking.
        average_precision=average_precision,
        lift_over_random=average_precision / positive_rate,
        # Trapezoid area under the PR curve, as the notebook computed it. It
        # interpolates between points, so it can differ a little from average precision.
        pr_auc_notebook=float(auc(recall_curve, precision_curve)),
        bootstrap_95ci=_bootstrap_ci(tp, fp, fn, tn, seed),
    )
    if baseline_scores is not None:
        # The simplest possible rule: rank payments by amount. The model should beat it.
        metrics["baseline_amount_average_precision"] = float(
            average_precision_score(y_true, baseline_scores)
        )
        # Same rule at the model's own operating point: flag the same number of payments.
        top = np.argsort(-np.asarray(baseline_scores), kind="stable")[: tp + fp]
        baseline_tp = int((y_true[top] == 1).sum())
        metrics["baseline_amount_at_same_alerts"] = _rates(
            baseline_tp, len(top) - baseline_tp, positives - baseline_tp
        )
    return EvaluationResult(metrics, precision_curve, recall_curve)


def _rates(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def _bootstrap_ci(tp: int, fp: int, fn: int, tn: int, seed: int) -> dict[str, list[float]]:
    """95% intervals for precision, recall and F1 at the chosen threshold.

    Resampling test rows with replacement is the same as drawing new confusion-matrix
    counts from a multinomial, which takes milliseconds instead of minutes on 1.3M rows.

    The intervals cover test-set sampling only, for this one model and threshold. They treat
    rows as independent and leave out how much a retrain with another seed would change.
    """
    counts = np.array([tp, fp, fn, tn])
    draws = np.random.default_rng(seed).multinomial(
        counts.sum(), counts / counts.sum(), BOOTSTRAP_SAMPLES
    )
    samples = [_rates(int(d[0]), int(d[1]), int(d[2])) for d in draws]
    return {
        name: [float(np.percentile([s[name] for s in samples], q)) for q in (2.5, 97.5)]
        for name in ("precision", "recall", "f1")
    }


def save_pr_curve(result: EvaluationResult, path: Path) -> None:
    """Uses the object-oriented Matplotlib API: no global state, no display needed."""
    if result.precision_curve is None or result.recall_curve is None:
        return
    m = result.metrics
    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    ax.plot(result.recall_curve, result.precision_curve, label=f"AP = {m['average_precision']:.3f}")
    ax.scatter(
        [m["recall"]],
        [m["precision"]],
        color="black",
        zorder=3,
        label=f"chosen threshold (F1 = {m['f1']:.3f})",
    )
    ax.axhline(m["positive_rate"], color="grey", linestyle=":", label="random ranking")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall (test split)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
