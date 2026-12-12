"""End-to-end tests: the whole pipeline, reproducibility, parity with the notebook."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

from paysim_pipeline import artifacts
from paysim_pipeline.cli import main
from paysim_pipeline.data import DataValidationError, load_transactions
from paysim_pipeline.features import input_columns
from paysim_pipeline.model import anomaly_scores, build_pipeline
from paysim_pipeline.pipeline import run_training
from paysim_pipeline.split import split_data
from tests.conftest import DEFAULT_CONFIG

EXPECTED_FILES = {"model.joblib", "metrics.json", "metadata.json", "config.yaml", "pr_curve.png"}


def test_training_run_writes_all_artifacts(make_config) -> None:
    run_dir = run_training(make_config(), run_id="run-a")
    assert {p.name for p in run_dir.iterdir()} == EXPECTED_FILES
    metrics = json.loads((run_dir / "metrics.json").read_text())
    test = metrics["test"]
    assert metrics["threshold_selection"]["strategy"] == "max_f1"
    assert 0 < test["average_precision"] <= 1
    assert test["lift_over_random"] > 1
    assert "baseline_amount_average_precision" in test
    assert set(test["bootstrap_95ci"]) == {"precision", "recall", "f1"}
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert len(metadata["data"]["sha256"]) == 64
    assert metadata["feature_names"][:2] == ["amount", "hour"]
    assert set(metadata["splits"]) == {"train", "validation", "test"}
    # No half-written staging folders left behind.
    assert not list(run_dir.parent.glob(".*partial"))


def test_same_config_and_data_give_identical_results(make_config, transactions) -> None:
    cfg = make_config()
    first = run_training(cfg, run_id="repro-1")
    second = run_training(cfg, run_id="repro-2")
    metrics_1 = json.loads((first / "metrics.json").read_text())
    metrics_2 = json.loads((second / "metrics.json").read_text())
    assert metrics_1 == metrics_2
    scores_1 = artifacts.load_model(first).anomaly_scores(transactions)
    scores_2 = artifacts.load_model(second).anomaly_scores(transactions)
    np.testing.assert_array_equal(scores_1, scores_2)


def test_labels_are_not_used_to_fit_the_model(make_config, transactions, tmp_path) -> None:
    """Shuffling the labels in the data file must not change a single score: the full
    training command never shows the labels to the forest (only the threshold uses them)."""
    shuffled = transactions.assign(
        isFraud=np.random.default_rng(1).permutation(transactions["isFraud"].to_numpy())
    )
    shuffled_csv = tmp_path / "shuffled.csv"
    shuffled.to_csv(shuffled_csv, index=False)

    original = run_training(make_config("threshold.strategy=alert_rate"), run_id="labels-real")
    relabelled = run_training(
        make_config(f"data.path={shuffled_csv}", "threshold.strategy=alert_rate"),
        run_id="labels-shuffled",
    )
    np.testing.assert_array_equal(
        artifacts.load_model(original).anomaly_scores(transactions),
        artifacts.load_model(relabelled).anomaly_scores(transactions),
    )


def test_alert_rate_threshold_flags_about_the_requested_share(make_config) -> None:
    run_dir = run_training(
        make_config("threshold.strategy=alert_rate", "threshold.alert_rate=0.02"), run_id="budget"
    )
    test = json.loads((run_dir / "metrics.json").read_text())["test"]
    assert test["alert_rate"] == pytest.approx(0.02, abs=0.01)


def test_saved_model_keeps_its_threshold(make_config, transactions) -> None:
    run_dir = run_training(make_config(), run_id="thr")
    model = artifacts.load_model(run_dir)
    saved = json.loads((run_dir / "metrics.json").read_text())["threshold_selection"]
    assert model.threshold == saved["threshold"]


def test_time_split_run(make_config) -> None:
    run_dir = run_training(make_config("split.strategy=time"), run_id="time")
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["split"]["strategy"] == "time"


def test_wrong_data_fingerprint_is_refused(make_config) -> None:
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        run_training(make_config(f"data.sha256={'f' * 64}"), run_id="bad-hash")


def test_latest_is_the_newest_finished_run(make_config, tmp_path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    run_training(make_config(), run_id="zz-old")  # sorts last by name, but is older
    newest = run_training(make_config(), run_id="aa-new")
    # A crashed run leaves a hidden staging folder: it must never count.
    crashed = artifacts_dir / ".crashed.partial"
    crashed.mkdir()
    (crashed / "metadata.json").write_text('{"created_at": "9999"}')
    assert artifacts.resolve_model_dir("latest", artifacts_dir) == newest


def test_cli_train_then_score(sample_csv: Path, tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    exit_code = main(
        [
            "train",
            "--config",
            str(DEFAULT_CONFIG),
            "--set",
            f"data.path={sample_csv}",
            "--set",
            "data.source_url=null",
            "--set",
            "data.sha256=null",
            "--set",
            f"output.artifacts_dir={artifacts_dir}",
            "--set",
            "model.n_estimators=20",
            "--run-id",
            "cli-run",
        ]
    )
    assert exit_code == 0

    output = tmp_path / "scores.csv"
    exit_code = main(
        [
            "score",
            "--input",
            str(sample_csv),
            "--output",
            str(output),
            "--artifacts-dir",
            str(artifacts_dir),
        ]
    )
    assert exit_code == 0
    scored = pd.read_csv(output)
    assert len(scored) == 20_000
    assert {"nameOrig", "anomaly_score", "is_anomaly", "model_run"} <= set(scored.columns)
    assert set(scored["is_anomaly"].unique()) <= {0, 1}
    assert (scored["model_run"] == "cli-run").all()


@pytest.mark.parametrize(
    "overrides",
    [
        ["data.path=does-not-exist.csv"],  # file does not exist
        ["features.numeric=[nameOrig]"],  # column not allowed as a feature
        ["split.test_size=0.9999"],  # too few validation frauds to tune the threshold
    ],
)
def test_cli_reports_bad_input_without_traceback(overrides, sample_csv, tmp_path) -> None:
    args = [
        "train",
        "--config",
        str(DEFAULT_CONFIG),
        "--set",
        "data.source_url=null",
        "--set",
        f"output.artifacts_dir={tmp_path}",
    ]
    args += ["--set", f"data.path={sample_csv}"]
    for item in overrides:
        args += ["--set", item]
    assert main(args) == 1


def test_parity_with_the_starter_notebook(sample_csv: Path, make_config) -> None:
    """With no validation split, the pipeline trains on exactly the notebook's rows with the
    notebook's features and seed, so the test scores must be identical. This proves the
    refactor changed structure, not behaviour."""
    # --- the notebook's code, unchanged in substance ---
    df = pd.read_csv(sample_csv)
    df["hour"] = df["step"] % 24
    df = pd.concat([df, pd.get_dummies(df["type"], prefix="type")], axis=1)
    feature_cols = ["amount", "hour"] + [c for c in df.columns if c.startswith("type_")]
    X, y = df[feature_cols].values, df["isFraud"].values
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = IsolationForest(n_estimators=100, contamination=0.005, n_jobs=-1, random_state=42)
    clf.fit(X_train)
    notebook_scores = -clf.decision_function(X_test)

    # --- the pipeline ---
    cfg = make_config(
        "split.validation_size=0",
        "threshold.strategy=fixed",
        "threshold.value=0.0",
        "model.n_estimators=100",
        "model.n_jobs=-1",
    )
    columns = input_columns(cfg.features)
    data = load_transactions(
        sample_csv, columns=columns, categories=cfg.features.categorical, with_label=True
    )
    splits = split_data(data, cfg.split, seed=cfg.seed)
    pipeline = build_pipeline(cfg.features, cfg.model, seed=cfg.seed)
    pipeline.fit(splits.train[columns])
    pipeline_scores = anomaly_scores(pipeline, splits.test, columns)

    np.testing.assert_array_equal(pipeline_scores, notebook_scores)
