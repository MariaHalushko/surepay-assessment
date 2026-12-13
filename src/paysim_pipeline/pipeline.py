"""The pipeline steps (prepare, fit, evaluate), the full training run, and batch scoring.

`paysim train` runs the three steps in memory. The commands in steps.py run the same functions
one at a time with files in between, which is what an orchestrator such as SageMaker needs.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from paysim_pipeline import artifacts
from paysim_pipeline.config import LABEL_COLUMN, STEP_COLUMN, PipelineConfig
from paysim_pipeline.data import (
    DataValidationError,
    dataset_sha256,
    ensure_dataset,
    load_transactions,
)
from paysim_pipeline.evaluate import (
    EvaluationResult,
    ThresholdSelection,
    evaluate,
    save_pr_curve,
    select_threshold_alert_rate,
    select_threshold_max_f1,
)
from paysim_pipeline.features import input_columns
from paysim_pipeline.model import AnomalyModel, anomaly_scores, build_pipeline
from paysim_pipeline.split import DataSplits, split_data

logger = logging.getLogger(__name__)

# Identifier columns copied to the scoring output when present, so flagged rows can be traced.
PASSTHROUGH_COLUMNS = ("step", "type", "amount", "nameOrig", "nameDest")


@contextmanager
def log_step(name: str) -> Iterator[None]:
    logger.info("%s ...", name)
    start = time.perf_counter()
    yield
    logger.info("%s done in %.1fs", name, time.perf_counter() - start)


@dataclass(frozen=True)
class PreparedData:
    splits: DataSplits
    path: str
    sha256: str


def prepare_data(cfg: PipelineConfig) -> PreparedData:
    """Step 1: get the data, check it and split it."""
    with log_step("Prepare data file"):
        data_path = ensure_dataset(cfg.data.path, cfg.data.source_url, cfg.data.sha256)
        data_hash = dataset_sha256(data_path)

    with log_step("Load and validate data"):
        df = load_transactions(
            data_path,
            columns=split_columns(input_columns(cfg.features)),
            categories=cfg.features.categorical,
            with_label=True,
        )
    logger.info("Loaded %d rows, positive rate %.4f%%", len(df), 100 * df[LABEL_COLUMN].mean())

    splits = split_data(df, cfg.split, seed=cfg.seed)
    for name, stats in splits.summary().items():
        logger.info(
            "%-10s %9d rows, fraud %.4f%%, steps %d to %d",
            name,
            stats["rows"],
            100 * stats["positive_rate"],
            *stats["steps"],
        )
    return PreparedData(splits=splits, path=str(data_path), sha256=data_hash)


def split_columns(model_columns: Sequence[str]) -> list[str]:
    """Columns kept in every split: step is needed to split by time, amount for the baseline."""
    return list(dict.fromkeys([*model_columns, STEP_COLUMN, "amount"]))


def fit_model(
    cfg: PipelineConfig, train: pd.DataFrame, validation: pd.DataFrame | None
) -> tuple[AnomalyModel, ThresholdSelection]:
    """Step 2: fit the forest on train, set the threshold on validation. Never sees test."""
    columns = input_columns(cfg.features)
    logger.info("Features from columns %s", columns)
    pipeline = build_pipeline(cfg.features, cfg.model, seed=cfg.seed)
    with log_step("Fit Isolation Forest"):
        # Unsupervised on purpose: labels are never passed to fit.
        pipeline.fit(train[columns])

    with log_step("Select threshold"):
        if cfg.threshold.strategy == "fixed":
            assert cfg.threshold.value is not None  # guaranteed by config validation
            selection = ThresholdSelection(threshold=cfg.threshold.value, strategy="fixed")
        else:
            assert validation is not None  # guaranteed by config validation
            validation_scores = anomaly_scores(pipeline, validation, columns)
            if cfg.threshold.strategy == "max_f1":
                selection = select_threshold_max_f1(
                    validation[LABEL_COLUMN].to_numpy(), validation_scores
                )
            else:
                assert cfg.threshold.alert_rate is not None  # guaranteed by config validation
                selection = select_threshold_alert_rate(validation_scores, cfg.threshold.alert_rate)
    logger.info("Threshold %.4f (%s)", selection.threshold, selection.strategy)

    model = AnomalyModel(
        pipeline=pipeline,
        threshold=selection.threshold,
        input_columns=tuple(columns),
        categories={k: list(v) for k, v in cfg.features.categorical.items()},
        feature_names=tuple(pipeline.named_steps["features"].get_feature_names_out()),
    )
    return model, selection


def evaluate_model(model: AnomalyModel, test: pd.DataFrame, *, seed: int) -> EvaluationResult:
    """Step 3: report on the untouched test split."""
    with log_step("Evaluate on test split"):
        result = evaluate(
            test[LABEL_COLUMN].to_numpy(),
            model.anomaly_scores(test),
            model.threshold,
            baseline_scores=test["amount"].to_numpy(),
            seed=seed,
        )
    _log_metrics(result.metrics)
    return result


def write_model(
    directory: Path,
    *,
    cfg: PipelineConfig,
    run_id: str,
    model: AnomalyModel,
    selection: ThresholdSelection,
    data_source: dict[str, str],
    split_summary: dict[str, Any],
) -> None:
    artifacts.save_model(model, directory)
    artifacts.write_yaml(directory / artifacts.CONFIG_FILE, cfg.model_dump(mode="json"))
    artifacts.write_json(
        directory / artifacts.METADATA_FILE,
        {
            "run_id": run_id,
            "created_at": datetime.now(UTC).isoformat(),
            "git_commit": artifacts.git_commit(),
            "data": data_source,
            "splits": split_summary,
            "threshold_selection": selection.as_dict(),
            "feature_names": list(model.feature_names),
            "environment": artifacts.environment_info(),
        },
    )


def write_evaluation(
    directory: Path, result: EvaluationResult, threshold_selection: dict[str, Any]
) -> None:
    artifacts.write_json(
        directory / artifacts.METRICS_FILE,
        {"test": result.metrics, "threshold_selection": threshold_selection},
    )
    save_pr_curve(result, directory / artifacts.PR_CURVE_FILE)


def run_training(cfg: PipelineConfig, *, run_id: str | None = None) -> Path:
    """Run all steps in memory and save everything to artifacts/<run_id>/.

    All randomness comes from cfg.seed (passed to the split, the forest and the bootstrap),
    so the same config + same data + same locked environment gives the same model and metrics.
    """
    run_id = run_id or artifacts.new_run_id()
    out_dir = cfg.output.artifacts_dir
    logger.info("Run %s", run_id)
    with artifacts.run_folder(out_dir, run_id) as staging:
        data = prepare_data(cfg)
        model, selection = fit_model(cfg, data.splits.train, data.splits.validation)
        result = evaluate_model(model, data.splits.test, seed=cfg.seed)
        with log_step("Save artifacts"):
            write_model(
                staging,
                cfg=cfg,
                run_id=run_id,
                model=model,
                selection=selection,
                data_source={"path": data.path, "sha256": data.sha256},
                split_summary=data.splits.summary(),
            )
            write_evaluation(staging, result, selection.as_dict())
    logger.info("Run saved to %s", out_dir / run_id)
    return out_dir / run_id


def _log_metrics(m: dict) -> None:
    if m.get("average_precision") is None:
        logger.warning("Test split has no fraud cases: only counts are reported")
        return
    ci = m["bootstrap_95ci"]
    logger.info(
        "Test: AP=%.3f (%.0fx random, amount-only baseline %.3f)  PR AUC=%.3f",
        m["average_precision"],
        m["lift_over_random"],
        m["baseline_amount_average_precision"],
        m["pr_auc_notebook"],
    )
    logger.info(
        "Test at threshold: precision=%.3f  recall=%.3f  F1=%.3f (95%% CI %.3f to %.3f)  "
        "alert rate=%.4f%%",
        m["precision"],
        m["recall"],
        m["f1"],
        *ci["f1"],
        100 * m["alert_rate"],
    )
    baseline = m["baseline_amount_at_same_alerts"]
    logger.info(
        "Flagging the same number of payments by amount only: precision=%.3f  recall=%.3f  F1=%.3f",
        baseline["precision"],
        baseline["recall"],
        baseline["f1"],
    )


def run_scoring(model_dir: Path, input_path: Path, output_path: Path) -> None:
    """Batch scoring with a saved model. Not a serving API, but it shows the saved artifact
    carries everything needed: features, model and threshold all come from the model file."""
    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.resolve() == input_path.resolve():
        raise DataValidationError(f"Input and output are the same file: {input_path}")
    if output_path.is_dir():
        raise IsADirectoryError(f"Output must be a file, not a folder: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = artifacts.load_model(model_dir)
    logger.info("Loaded model from %s (threshold %.4f)", model_dir, model.threshold)

    with log_step("Load and validate input"):
        df = load_transactions(
            input_path,
            columns=list(model.input_columns),
            categories=model.categories,
            with_label=False,  # labels are not needed (or used) for scoring
            optional_columns=PASSTHROUGH_COLUMNS,
        )

    with log_step("Score"):
        scores = model.anomaly_scores(df)
        output = df[[c for c in PASSTHROUGH_COLUMNS if c in df.columns]].copy()
        output["anomaly_score"] = scores
        output["is_anomaly"] = model.flags(scores)
        output["model_run"] = Path(model_dir).name  # which model produced these scores

    # Write under a temporary name first: a crash never leaves a half-written result file.
    partial = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex[:6]}.partial")
    try:
        output.to_csv(partial, index=False)
        partial.replace(output_path)
    finally:
        partial.unlink(missing_ok=True)
    logger.info(
        "Scored %d rows, flagged %d (%.4f%%). Written to %s",
        len(output),
        int(output["is_anomaly"].sum()),
        100 * output["is_anomaly"].mean(),
        output_path,
    )
