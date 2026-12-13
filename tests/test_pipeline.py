"""End-to-end tests: the whole pipeline, reproducibility, parity with the notebook."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pytest
import yaml

from paysim_pipeline import artifacts, pipeline
from paysim_pipeline.cli import main
from paysim_pipeline.config import ConfigError, PipelineConfig, load_config
from paysim_pipeline.data import DataValidationError, load_transactions
from paysim_pipeline.evaluate import (
    evaluate,
    select_threshold_alert_rate,
    select_threshold_max_f1,
)
from paysim_pipeline.features import input_columns
from paysim_pipeline.model import build_pipeline
from paysim_pipeline.pipeline import run_scoring, run_training
from paysim_pipeline.split import split_data
from tests.conftest import DEFAULT_CONFIG

NOTEBOOK = Path(__file__).resolve().parents[1] / "paysim_starter.ipynb"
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


def test_parity_with_the_starter_notebook(
    make_config, sample_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs the code cells of the real notebook and a real training run. With no validation
    split and the same seed, the scores must be identical: the refactor changed structure,
    not behaviour. If either the notebook or the pipeline drifts, this fails."""
    monkeypatch.chdir(tmp_path)  # the notebook reads the CSV from, and saves to, this folder
    matplotlib.use("Agg")
    (tmp_path / "PS_20174392719_1491204439457_log.csv").symlink_to(sample_csv)
    notebook: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for cell in json.loads(NOTEBOOK.read_text())["cells"]:
            if cell["cell_type"] == "code":
                exec("".join(cell["source"]), notebook)

    run_dir = run_training(
        make_config(
            "split.validation_size=0",
            "threshold.strategy=fixed",
            "threshold.value=0.0",
            "model.n_estimators=100",
        ),
        run_id="parity",
    )
    np.testing.assert_array_equal(
        artifacts.load_model(run_dir).anomaly_scores(notebook["df"]),
        -notebook["clf"].decision_function(notebook["X"]),
    )
    test = json.loads((run_dir / "metrics.json").read_text())["test"]
    assert test["pr_auc_notebook"] == notebook["pr_auc"]


# --------------------------------------------------------------- each split has one job


def _load(cfg: PipelineConfig) -> pd.DataFrame:
    return load_transactions(
        cfg.data.path,
        columns=input_columns(cfg.features),
        categories=cfg.features.categorical,
        with_label=True,
    )


@pytest.mark.parametrize("strategy", ["max_f1", "alert_rate"])
def test_training_uses_each_split_for_its_own_job(make_config, strategy: str) -> None:
    """Fit on train, tune on validation, report on test. Rebuilt by hand and compared exactly,
    so tuning on the test split (the notebook's leak) can never come back unnoticed."""
    cfg = make_config(f"threshold.strategy={strategy}", "seed=7")
    run_dir = run_training(cfg, run_id="r")
    saved = json.loads((run_dir / "metrics.json").read_text())

    columns = input_columns(cfg.features)
    splits = split_data(_load(cfg), cfg.split, seed=7)
    fitted = build_pipeline(cfg.features, cfg.model, seed=7).fit(splits.train[columns])
    validation_scores = -fitted.decision_function(splits.validation[columns])
    if strategy == "max_f1":
        expected = select_threshold_max_f1(splits.validation["isFraud"], validation_scores)
    else:
        expected = select_threshold_alert_rate(validation_scores, cfg.threshold.alert_rate)
    assert saved["threshold_selection"]["threshold"] == expected.threshold
    report = evaluate(
        splits.test["isFraud"],
        -fitted.decision_function(splits.test[columns]),
        expected.threshold,
        baseline_scores=splits.test["amount"],
        seed=7,
    )
    assert saved["test"] == report.metrics


# ------------------------------------------------------------------------------ scoring


def test_scored_csv_matches_the_saved_model(make_config, transactions, tmp_path) -> None:
    run_dir = run_training(make_config(), run_id="r")
    unlabelled = tmp_path / "in.csv"
    transactions.drop(columns="isFraud").to_csv(unlabelled, index=False)
    run_scoring(run_dir, unlabelled, tmp_path / "out.csv")

    scored, model = pd.read_csv(tmp_path / "out.csv"), artifacts.load_model(run_dir)
    expected = model.anomaly_scores(transactions)
    np.testing.assert_allclose(scored["anomaly_score"], expected)
    np.testing.assert_array_equal(scored["is_anomaly"], expected >= model.threshold)
    assert 0 < scored["is_anomaly"].sum() < len(scored) / 2
    assert scored["nameOrig"].tolist() == transactions["nameOrig"].tolist()


def test_scoring_never_overwrites_its_input(make_config, transactions, tmp_path) -> None:
    run_dir = run_training(make_config(), run_id="r")
    source = tmp_path / "in.csv"
    transactions.to_csv(source, index=False)
    before = source.read_bytes()
    (tmp_path / "sub").mkdir()
    with pytest.raises(DataValidationError, match="same file"):
        run_scoring(run_dir, source, tmp_path / "sub" / ".." / "in.csv")
    assert source.read_bytes() == before
    with pytest.raises(IsADirectoryError):
        run_scoring(run_dir, source, tmp_path / "sub")


def test_crash_while_writing_scores_leaves_no_file(
    make_config, sample_csv, tmp_path, monkeypatch
) -> None:
    run_dir = run_training(make_config(), run_id="r")

    def half_written(_self: pd.DataFrame, path: Path, **_kwargs: object) -> None:
        Path(path).write_text("step,ty")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", half_written)
    with pytest.raises(OSError, match="disk full"):
        run_scoring(run_dir, sample_csv, tmp_path / "out" / "scores.csv")
    assert list((tmp_path / "out").iterdir()) == []


# ------------------------------------------------------------------- run folder and files


def test_crash_while_saving_leaves_no_run(make_config, monkeypatch, tmp_path) -> None:
    def disk_full(*_args: object) -> None:
        # Not even visible while it is being written, in case the process is killed here.
        assert not (tmp_path / "artifacts" / "r").exists()
        raise RuntimeError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "save_pr_curve", disk_full)
        with pytest.raises(RuntimeError):
            run_training(make_config(), run_id="r")
    assert list((tmp_path / "artifacts").iterdir()) == []

    stale = tmp_path / "artifacts" / ".r.partial"  # left by a run that was killed
    stale.mkdir()
    (stale / "old.txt").touch()
    run_dir = run_training(make_config(), run_id="r")
    assert {p.name for p in run_dir.iterdir()} == EXPECTED_FILES


@pytest.mark.parametrize("run_id", ["../escape", "a/b", ".hidden", "", " ", "latest"])
def test_bad_run_ids_are_refused(run_id: str, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Invalid run id"), artifacts.run_folder(tmp_path, run_id):
        pass
    assert list(tmp_path.iterdir()) == []


def test_output_problems_fail_before_training(make_config, monkeypatch, tmp_path) -> None:
    def must_not_run(*_args: object) -> None:
        raise AssertionError("started working before checking the output folder")

    monkeypatch.setattr(pipeline, "prepare_data", must_not_run)
    (tmp_path / "artifacts" / "taken").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run_training(make_config(), run_id="taken")
    (tmp_path / "a-file").touch()
    with pytest.raises(OSError):
        run_training(make_config(f"output.artifacts_dir={tmp_path / 'a-file'}"), run_id="r")


def test_metadata_and_config_describe_the_run(make_config, monkeypatch, sample_csv) -> None:
    monkeypatch.setenv("GIT_COMMIT", "abc-dirty")
    cfg = make_config("threshold.strategy=fixed", "threshold.value=0.01", "split.validation_size=0")
    run_dir = run_training(cfg, run_id="r")
    metadata = json.loads((run_dir / "metadata.json").read_text())
    age = datetime.now(UTC) - datetime.fromisoformat(metadata["created_at"])
    assert timedelta(0) <= age < timedelta(minutes=5)
    assert (metadata["run_id"], metadata["git_commit"]) == ("r", "abc-dirty")
    assert metadata["data"]["sha256"] == hashlib.sha256(sample_csv.read_bytes()).hexdigest()
    assert metadata["environment"]["packages"]["scikit-learn"]
    assert load_config(run_dir / "config.yaml") == cfg
    assert artifacts.load_model(run_dir).threshold == 0.01


def test_model_file_checks(make_config, caplog) -> None:
    run_dir = run_training(make_config(), run_id="r")
    path = run_dir / "model.joblib"
    caplog.clear()
    artifacts.load_model(run_dir)
    assert not caplog.records
    payload = joblib.load(path)
    joblib.dump({**payload, "sklearn_version": "0.1"}, path)
    artifacts.load_model(run_dir)
    assert "scores may differ" in caplog.text
    joblib.dump({**payload, "format_version": 99}, path)
    with pytest.raises(artifacts.ModelLoadError, match="Unsupported"):
        artifacts.load_model(run_dir)
    path.write_text("junk")
    with pytest.raises(artifacts.ModelLoadError, match="not a readable model"):
        artifacts.load_model(run_dir)


def test_explicit_model_dir_is_used(tmp_path: Path) -> None:
    assert artifacts.resolve_model_dir(tmp_path / "old", tmp_path) == tmp_path / "old"


def test_uncommitted_changes_are_marked_dirty(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(tmp_path)]
    (tmp_path / "f").write_text("a")
    for command in (["init", "-q"], ["add", "f"], ["commit", "-qm", "x", "--no-gpg-sign"]):
        subprocess.run([*git, *command], check=True)
    assert not artifacts.git_commit(tmp_path).endswith("-dirty")
    (tmp_path / "f").write_text("b")
    assert artifacts.git_commit(tmp_path).endswith("-dirty")


# ---------------------------------------------------------------------------------- CLI


def test_cli_uses_the_config_from_the_environment(monkeypatch, tmp_path) -> None:
    # The Docker image relies on this: its config is not in the working directory.
    config = tmp_path / "other.yaml"
    config.write_text("data: {path: x.csv}\nseed: 123\n")
    monkeypatch.setenv("PAYSIM_CONFIG", str(config))
    seen = []
    monkeypatch.setattr("paysim_pipeline.cli.run_training", lambda cfg, run_id: seen.append(cfg))
    assert main(["train"]) == 0
    assert seen[0].seed == 123


def test_cli_passes_the_chosen_model_dir(monkeypatch, tmp_path) -> None:
    seen = []
    monkeypatch.setattr("paysim_pipeline.cli.run_scoring", lambda *args: seen.append(args))
    main(["score", "--input", "a.csv", "--output", "b.csv", "--model-dir", str(tmp_path / "m")])
    assert seen == [(tmp_path / "m", Path("a.csv"), Path("b.csv"))]


@pytest.mark.parametrize(
    ("error", "handled"),
    [
        (FileExistsError("x"), True),
        (PermissionError("x"), True),
        (artifacts.ModelLoadError("x"), True),
        (RuntimeError("bug"), False),
    ],
)
def test_only_expected_errors_are_shortened(monkeypatch, error: Exception, handled: bool) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr("paysim_pipeline.cli.run_training", fail)
    args = ["train", "--config", str(DEFAULT_CONFIG)]
    if handled:
        assert main(args) == 1
    else:  # a real bug must keep its traceback
        with pytest.raises(RuntimeError):
            main(args)


def test_generated_run_ids_are_unique() -> None:
    # Two runs can start in the same second.
    assert len({artifacts.new_run_id() for _ in range(50)}) == 50
