"""End-to-end steps: train (load, validate, split, fit, tune, evaluate, save) and score."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from paysim_pipeline import artifacts
from paysim_pipeline.config import LABEL_COLUMN, STEP_COLUMN, PipelineConfig
from paysim_pipeline.data import (
    DataValidationError,
    ensure_dataset,
    file_sha256,
    load_transactions,
)
from paysim_pipeline.evaluate import (
    ThresholdSelection,
    evaluate,
    save_pr_curve,
    select_threshold_alert_rate,
    select_threshold_max_f1,
)
from paysim_pipeline.features import input_columns
from paysim_pipeline.model import AnomalyModel, anomaly_scores, build_pipeline
from paysim_pipeline.split import split_data

logger = logging.getLogger(__name__)

# Identifier columns copied to the scoring output when present, so flagged rows can be traced.
PASSTHROUGH_COLUMNS = ("step", "type", "amount", "nameOrig", "nameDest")


@contextmanager
def log_step(name: str) -> Iterator[None]:
    logger.info("%s ...", name)
    start = time.perf_counter()
    yield
    logger.info("%s done in %.1fs", name, time.perf_counter() - start)


def run_training(cfg: PipelineConfig, *, run_id: str | None = None) -> Path:
    """Train, tune and evaluate a model, then save everything to artifacts/<run_id>/.

    All randomness comes from cfg.seed (passed to the split, the forest and the bootstrap),
    so the same config + same data + same locked environment gives the same model and metrics.
    """
    run_id = run_id or artifacts.new_run_id()
    columns = input_columns(cfg.features)
    logger.info("Run %s: features from columns %s", run_id, columns)

    with log_step("Prepare data file"):
        data_path = ensure_dataset(cfg.data.path, cfg.data.source_url)
        data_hash = file_sha256(data_path)
        if cfg.data.sha256 and data_hash != cfg.data.sha256:
            raise DataValidationError(
                f"SHA-256 mismatch for {data_path}: expected {cfg.data.sha256}, got {data_hash}"
            )

    with log_step("Load and validate data"):
        df = load_transactions(
            data_path,
            # step is needed for splitting by time, amount for the simple baseline
            columns=list(dict.fromkeys([*columns, STEP_COLUMN, "amount"])),
            categories=cfg.features.categorical,
            with_label=True,
        )
    logger.info("Loaded %d rows, positive rate %.4f%%", len(df), 100 * df[LABEL_COLUMN].mean())

    splits = split_data(df, cfg.split, seed=cfg.seed)
    del df
    for name, stats in splits.summary().items():
        logger.info(
            "%-10s %9d rows, fraud %.4f%%, steps %d to %d",
            name,
            stats["rows"],
            100 * stats["positive_rate"],
            *stats["steps"],
        )

    pipeline = build_pipeline(cfg.features, cfg.model, seed=cfg.seed)
    with log_step("Fit Isolation Forest"):
        # Unsupervised on purpose: labels are never passed to fit.
        pipeline.fit(splits.train[columns])

    with log_step("Select threshold"):
        if cfg.threshold.strategy == "fixed":
            selection = ThresholdSelection(threshold=float(cfg.threshold.value), strategy="fixed")
        else:
            assert splits.validation is not None  # guaranteed by config validation
            validation_scores = anomaly_scores(pipeline, splits.validation, columns)
            if cfg.threshold.strategy == "max_f1":
                selection = select_threshold_max_f1(
                    splits.validation[LABEL_COLUMN].to_numpy(), validation_scores
                )
            else:
                selection = select_threshold_alert_rate(validation_scores, cfg.threshold.alert_rate)
    logger.info("Threshold %.4f (%s)", selection.threshold, selection.strategy)

    model = AnomalyModel(
        pipeline=pipeline,
        threshold=selection.threshold,
        input_columns=tuple(columns),
        categories={k: list(v) for k, v in cfg.features.categorical.items()},
        feature_names=tuple(pipeline.named_steps["features"].get_feature_names_out()),
    )

    with log_step("Evaluate on test split"):
        result = evaluate(
            splits.test[LABEL_COLUMN].to_numpy(),
            model.anomaly_scores(splits.test),
            model.threshold,
            baseline_scores=splits.test["amount"].to_numpy(),
            seed=cfg.seed,
        )
    _log_metrics(result.metrics)

    with log_step("Save artifacts"):
        out_dir = cfg.output.artifacts_dir
        staging = artifacts.staging_dir(out_dir, run_id)
        artifacts.save_model(model, staging)
        artifacts.write_json(
            staging / artifacts.METRICS_FILE,
            {"test": result.metrics, "threshold_selection": selection.as_dict()},
        )
        artifacts.write_yaml(staging / artifacts.CONFIG_FILE, cfg.model_dump(mode="json"))
        artifacts.write_json(
            staging / artifacts.METADATA_FILE,
            {
                "run_id": run_id,
                "created_at": datetime.now(UTC).isoformat(),
                "git_commit": artifacts.git_commit(),
                "data": {"path": str(data_path), "sha256": data_hash},
                "splits": splits.summary(),
                "feature_names": list(model.feature_names),
                "environment": artifacts.environment_info(),
            },
        )
        save_pr_curve(result, staging / artifacts.PR_CURVE_FILE)
        run_dir = artifacts.finalize_run(staging, out_dir, run_id)

    logger.info("Run saved to %s", run_dir)
    return run_dir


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


def run_scoring(model_dir: Path, input_path: Path, output_path: Path) -> None:
    """Batch scoring with a saved model. Not a serving API, but it shows the saved artifact
    carries everything needed: features, model and threshold all come from the model file."""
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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    logger.info(
        "Scored %d rows, flagged %d (%.4f%%). Written to %s",
        len(output),
        int(output["is_anomaly"].sum()),
        100 * output["is_anomaly"].mean(),
        output_path,
    )
