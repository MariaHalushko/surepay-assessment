"""The pipeline steps as separate commands, with files in between.

    prepare    raw data            -> train / validation / test Parquet + config + data facts
    fit        prepared folder     -> model folder (model, config, metadata)
    evaluate   prepared + model    -> metrics.json and the precision-recall curve

An orchestrator can run, retry and scale each step on its own. They call the same functions as
`paysim train` and a test checks that both routes give identical results. The folders are plain
local paths: SageMaker copies S3 data to /opt/ml/... before a step and uploads the results after
it, so this code needs no AWS library. Unlike `train`, a step writes straight into the folder it
is given (that folder is a mount, which cannot be renamed); its exit code says if it finished.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from paysim_pipeline import artifacts
from paysim_pipeline.config import ConfigError, PipelineConfig, load_config
from paysim_pipeline.data import load_transactions
from paysim_pipeline.features import input_columns
from paysim_pipeline.pipeline import (
    evaluate_model,
    fit_model,
    prepare_data,
    split_columns,
    write_evaluation,
    write_model,
)

logger = logging.getLogger(__name__)

PREPARED_FILE = "prepared.json"


def run_prepare(cfg: PipelineConfig, output_dir: Path) -> None:
    _claim_output(output_dir, PREPARED_FILE)
    data = prepare_data(cfg)
    parts = {
        "train": data.splits.train,
        "validation": data.splits.validation,
        "test": data.splits.test,
    }
    for name, part in parts.items():
        if part is not None:
            part.to_parquet(_split_file(output_dir, name), index=False)
    artifacts.write_yaml(output_dir / artifacts.CONFIG_FILE, cfg.model_dump(mode="json"))
    artifacts.write_json(
        output_dir / PREPARED_FILE,
        {
            "data": {"path": data.path, "sha256": data.sha256},
            "splits": data.splits.summary(),
        },
    )
    logger.info("Prepared data saved to %s", output_dir)


def run_fit(data_dir: Path, model_dir: Path, overrides: Sequence[str] = ()) -> None:
    """Uses the config saved by prepare. Model and threshold settings can be overridden;
    the data, split and seed cannot, because the prepared files already depend on them."""
    prepared_cfg = load_config(data_dir / artifacts.CONFIG_FILE)
    cfg = load_config(data_dir / artifacts.CONFIG_FILE, overrides)
    if (cfg.data, cfg.split, cfg.seed) != (
        prepared_cfg.data,
        prepared_cfg.split,
        prepared_cfg.seed,
    ):
        raise ConfigError("data, split and seed are set in the prepare step; run prepare again")
    _claim_output(model_dir, artifacts.MODEL_FILE)
    prepared = artifacts.read_json(data_dir / PREPARED_FILE)

    # The training rows are loaded without their labels: this step cannot leak them.
    train = _load_split(data_dir, "train", cfg, with_label=False)
    validation = (
        _load_split(data_dir, "validation", cfg, with_label=True)
        if cfg.split.validation_size > 0
        else None
    )
    model, selection = fit_model(cfg, train, validation)
    write_model(
        model_dir,
        cfg=cfg,
        run_id=artifacts.new_run_id(),
        model=model,
        selection=selection,
        data_source=prepared["data"],
        split_summary=prepared["splits"],
    )
    logger.info("Model saved to %s", model_dir)


def run_evaluate(data_dir: Path, model_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with artifacts.open_model_dir(model_dir) as model_files:
        model = artifacts.load_model(model_files)
        cfg = load_config(model_files / artifacts.CONFIG_FILE)
        metadata = artifacts.read_json(model_files / artifacts.METADATA_FILE)
    if metadata["splits"] != artifacts.read_json(data_dir / PREPARED_FILE)["splits"]:
        raise ConfigError(f"The model was not trained on the prepared data in {data_dir}")
    test = _load_split(data_dir, "test", cfg, with_label=True)
    result = evaluate_model(model, test, seed=cfg.seed)
    write_evaluation(output_dir, result, metadata["threshold_selection"])
    logger.info("Evaluation saved to %s", output_dir)


def _split_file(directory: Path, name: str) -> Path:
    return directory / f"{name}.parquet"


def _load_split(
    data_dir: Path, name: str, cfg: PipelineConfig, *, with_label: bool
) -> pd.DataFrame:
    return load_transactions(
        _split_file(data_dir, name),
        columns=split_columns(input_columns(cfg.features)),
        categories=cfg.features.categorical,
        with_label=with_label,
    )


def _claim_output(directory: Path, marker: str) -> None:
    """Create the folder before the slow work, and never mix two runs in one folder."""
    if (directory / marker).exists():
        raise FileExistsError(f"{directory} already holds the output of an earlier run")
    directory.mkdir(parents=True, exist_ok=True)
