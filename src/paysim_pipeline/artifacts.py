"""Saving and loading run outputs.

Each training run writes one folder:

    artifacts/<run_id>/
        model.joblib     features + Isolation Forest + threshold (AnomalyModel)
        metrics.json     test metrics and the threshold selection on validation
        metadata.json    what produced this model: data hash, git commit, split stats, versions
        config.yaml      the fully resolved config, so the run can be repeated exactly
        pr_curve.png     precision-recall curve on the test split

The folder is written under a temporary name and renamed at the end, so a crashed run
never looks like a finished one. It is created before training starts, so a bad run id or
a read-only disk fails in the first second and not after the model is trained.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import yaml

from paysim_pipeline.config import ConfigError
from paysim_pipeline.model import AnomalyModel

logger = logging.getLogger(__name__)

MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"
METADATA_FILE = "metadata.json"
CONFIG_FILE = "config.yaml"
PR_CURVE_FILE = "pr_curve.png"
MODEL_ARCHIVE = "model.tar.gz"  # how SageMaker stores the output of a training job
MODEL_FORMAT_VERSION = 1


class ModelLoadError(ValueError):
    """Raised when a model file is corrupt or has an unsupported format."""


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"


def check_run_id(run_id: str) -> None:
    """The run id becomes a folder name, so it must not be able to point anywhere else."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id) or run_id == "latest":
        raise ConfigError(
            f"Invalid run id {run_id!r}: use letters, digits, '.', '_' and '-', starting with "
            "a letter or digit ('latest' is reserved)"
        )


@contextmanager
def run_folder(artifacts_dir: Path, run_id: str) -> Iterator[Path]:
    """A staging folder that becomes artifacts/<run_id>/ on success and is removed on failure."""
    check_run_id(run_id)
    final = artifacts_dir / run_id
    if final.exists():
        raise FileExistsError(f"Run folder already exists: {final}")
    staging = artifacts_dir / f".{run_id}.partial"
    if staging.exists():  # left by a run that was killed
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        yield staging
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def save_model(model: AnomalyModel, directory: Path) -> None:
    payload = {
        "format_version": MODEL_FORMAT_VERSION,
        "sklearn_version": _package_version("scikit-learn"),
        "model": model,
    }
    joblib.dump(payload, directory / MODEL_FILE)


def load_model(model_dir: Path) -> AnomalyModel:
    """Only load artifacts you produced yourself: joblib/pickle can execute code.

    The model needs this package and a compatible scikit-learn installed to load.
    """
    path = Path(model_dir) / MODEL_FILE
    if not path.is_file():
        raise FileNotFoundError(f"No model found at {path}")
    try:
        payload = joblib.load(path)
    except Exception as exc:  # a corrupt pickle can raise almost anything
        raise ModelLoadError(f"{path} is not a readable model file: {exc!r}") from exc
    found = payload.get("format_version") if isinstance(payload, dict) else None
    if found != MODEL_FORMAT_VERSION:
        raise ModelLoadError(f"Unsupported model format in {path}: {found}")
    trained_with, installed = payload.get("sklearn_version"), _package_version("scikit-learn")
    if trained_with != installed:
        logger.warning(
            "Model was trained with scikit-learn %s but %s is installed; scores may differ",
            trained_with,
            installed,
        )
    return payload["model"]


@contextmanager
def open_model_dir(model_dir: Path) -> Iterator[Path]:
    """The run folder itself, or its unpacked content if it holds a SageMaker model.tar.gz."""
    model_dir = Path(model_dir)
    archive = model_dir / MODEL_ARCHIVE
    if (model_dir / MODEL_FILE).is_file() or not archive.is_file():
        yield model_dir
        return
    with tempfile.TemporaryDirectory() as tmp:
        try:
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")  # refuses paths outside the folder
        except tarfile.TarError as exc:
            raise ModelLoadError(f"Could not unpack {archive}: {exc}") from exc
        yield Path(tmp)


def resolve_model_dir(model_dir: str | Path, artifacts_dir: Path) -> Path:
    """`latest` = the most recently created finished run (temporary folders are skipped)."""
    if str(model_dir) != "latest":
        return Path(model_dir)
    artifacts_dir = Path(artifacts_dir)
    runs = [
        p
        for p in (artifacts_dir.iterdir() if artifacts_dir.is_dir() else [])
        if not p.name.startswith(".") and (p / METADATA_FILE).is_file()
    ]
    if not runs:
        raise FileNotFoundError(f"No finished training runs in {artifacts_dir}")
    return max(runs, key=lambda p: json.loads((p / METADATA_FILE).read_text())["created_at"])


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def git_commit(source_dir: Path = Path(__file__).parent) -> str | None:
    """Commit of the code that produced the model, with "-dirty" if files were changed.

    Looks at the folder this code lives in, not the folder the command is run from.
    Inside Docker there is no .git folder, so the image build passes it in as GIT_COMMIT.
    """
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
            cwd=source_dir,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def environment_info() -> dict[str, Any]:
    packages = ["paysim-pipeline", "scikit-learn", "pandas", "numpy", "joblib"]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _package_version(name) for name in packages},
    }


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None
