"""The separate steps must do exactly what `paysim train` does, with files in between."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from paysim_pipeline import artifacts
from paysim_pipeline.cli import main
from paysim_pipeline.config import ConfigError
from paysim_pipeline.pipeline import run_training
from paysim_pipeline.steps import run_evaluate, run_fit, run_prepare

FIXED = ["split.validation_size=0", "threshold.strategy=fixed", "threshold.value=0.0"]


@pytest.mark.parametrize("overrides", [[], ["split.strategy=time"], FIXED])
def test_steps_give_the_same_result_as_train(make_config, transactions, tmp_path, overrides):
    cfg = make_config(*overrides)
    full_run = run_training(cfg, run_id="full")

    prepared, model_dir, report = tmp_path / "prepared", tmp_path / "model", tmp_path / "report"
    run_prepare(cfg, prepared)
    run_fit(prepared, model_dir)
    run_evaluate(prepared, model_dir, report)

    assert json.loads((report / "metrics.json").read_text()) == json.loads(
        (full_run / "metrics.json").read_text()
    )
    assert (report / "pr_curve.png").is_file()
    np.testing.assert_array_equal(
        artifacts.load_model(model_dir).anomaly_scores(transactions),
        artifacts.load_model(full_run).anomaly_scores(transactions),
    )
    for key in ("data", "splits", "threshold_selection", "feature_names"):
        assert (
            artifacts.read_json(model_dir / "metadata.json")[key]
            == artifacts.read_json(full_run / "metadata.json")[key]
        )


def test_steps_through_the_cli_with_a_sagemaker_archive(sample_csv: Path, tmp_path: Path) -> None:
    prepared, model_dir, report = tmp_path / "prepared", tmp_path / "model", tmp_path / "report"
    raw = tmp_path / "raw"  # SageMaker hands over a folder, not a file
    raw.mkdir()
    pd.read_csv(sample_csv).to_parquet(raw / "part-0.parquet")
    config = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    settings = [f"data.path={raw}", "data.source_url=null", "data.sha256=null"]
    sets = [arg for s in settings for arg in ("--set", s)]
    assert main(["prepare", "--config", str(config), *sets, "--output", str(prepared)]) == 0
    fit = ["fit", "--data", str(prepared), "--model-dir", str(model_dir)]
    assert main([*fit, "--set", "model.n_estimators=5"]) == 0
    assert len(artifacts.load_model(model_dir).pipeline.named_steps["model"].estimators_) == 5

    packed = tmp_path / "packed"
    packed.mkdir()
    with tarfile.open(packed / "model.tar.gz", "w:gz") as tar:
        for file in model_dir.iterdir():
            tar.add(file, arcname=file.name)
    evaluate = ["evaluate", "--data", str(prepared), "--model-dir", str(packed)]
    assert main([*evaluate, "--output", str(report)]) == 0
    assert (report / "metrics.json").is_file()


def test_fit_needs_neither_test_data_nor_training_labels(make_config, tmp_path) -> None:
    prepared = tmp_path / "prepared"
    run_prepare(make_config(), prepared)
    (prepared / "test.parquet").unlink()
    train = pd.read_parquet(prepared / "train.parquet")
    train.drop(columns="isFraud").to_parquet(prepared / "train.parquet")
    run_fit(prepared, tmp_path / "model")
    assert (tmp_path / "model" / "model.joblib").is_file()


@pytest.mark.parametrize("override", ["seed=1", "split.test_size=0.3", "data.path=other.csv"])
def test_fit_cannot_change_what_prepare_decided(make_config, tmp_path, override: str) -> None:
    run_prepare(make_config(), tmp_path / "prepared")
    with pytest.raises(ConfigError, match="prepare again"):
        run_fit(tmp_path / "prepared", tmp_path / "model", [override])


def test_outputs_of_two_runs_are_never_mixed(make_config, tmp_path) -> None:
    run_prepare(make_config(), tmp_path / "prepared")
    with pytest.raises(FileExistsError):
        run_prepare(make_config(), tmp_path / "prepared")
    run_fit(tmp_path / "prepared", tmp_path / "model")
    with pytest.raises(FileExistsError):
        run_fit(tmp_path / "prepared", tmp_path / "model")


def test_evaluate_refuses_a_model_from_other_data(make_config, tmp_path) -> None:
    run_prepare(make_config(), tmp_path / "a")
    run_prepare(make_config("split.test_size=0.3"), tmp_path / "b")
    run_fit(tmp_path / "a", tmp_path / "model")
    with pytest.raises(ConfigError, match="not trained on"):
        run_evaluate(tmp_path / "b", tmp_path / "model", tmp_path / "report")


def test_prepared_config_is_complete(make_config, tmp_path) -> None:
    run_prepare(make_config("seed=9"), tmp_path / "prepared")
    assert yaml.safe_load((tmp_path / "prepared" / "config.yaml").read_text())["seed"] == 9
