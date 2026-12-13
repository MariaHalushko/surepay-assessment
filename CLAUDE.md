# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Reproducible training pipeline for an Isolation Forest anomaly detector on PaySim transactions. Grew out of `paysim_starter.ipynb`. **The model and features are intentionally unchanged from the notebook** (Isolation Forest on `amount`, hour-of-day, one-hot `type`); the value is in structure and correctness, not modeling. Parity with the notebook is tested and must stay green — do not change the model/features to "improve" results.

## Commands (uv-based; `make help` lists all)

```bash
make install     # uv sync --locked — exact locked deps into .venv
make run         # uv run paysim train — full pipeline; downloads ~500MB CSV if missing
make score       # uv run paysim score --input <csv> --output artifacts/scores.csv
make test        # uv run pytest — synthetic data, no download
make lint        # ruff check + ruff format --check
make format      # ruff format + ruff check --fix
make check       # lint + test (what CI runs, minus the Docker build)
make smoke       # full pipeline on a small synthetic file (seconds, no download)
make sagemaker-smoke  # prepare/fit/evaluate in separate containers with /opt/ml mounts (no AWS)
```

- Run a single test: `uv run pytest tests/test_pipeline.py::test_parity_with_the_starter_notebook`
- CLI directly: `uv run paysim train` / `uv run paysim score ...`; single steps: `paysim prepare|fit|evaluate`
- Config overrides (no code change / no rebuild): `uv run paysim train --set split.strategy=time --set model.n_estimators=200`
- Docker: `make docker-build`, `make docker-run`, `make docker-smoke` (runs as current user; mounts `$PWD` to `/workspace`).

CI (`.github/workflows/ci.yml`) = `uv sync --locked`, `ruff check`, `ruff format --check`, `pytest`, `make docker-build docker-smoke`, `make sagemaker-smoke`. No deploy.

## Architecture

`src/paysim_pipeline/` is a linear pipeline wired together in `pipeline.py` (`run_training`, `run_scoring`). Data flows: `data` → `split` → `features`+`model` (one sklearn `Pipeline`) → `evaluate` → `artifacts`.

- **`steps.py`** — the same steps as separate commands with files in between, for an orchestrator (SageMaker). They reuse the functions in `pipeline.py`; a test asserts both routes give identical results.
- **`config.py`** — Pydantic models (`PipelineConfig`), strict (`extra="forbid"`, so a typo'd key is an error). YAML + repeatable `--set dotted.key=value` overrides. Cross-field validation lives here (e.g. `validation_size=0` requires `threshold.strategy=fixed` to prevent tuning on the test set).
- **`data.py`** — download (atomic: temp name → rename; optional SHA-256 gate), load only needed columns with explicit dtypes, validate (missing cols/values, negatives, unknown types, non-binary labels — all problems reported together). Raises `DataValidationError`.
- **`split.py`** — random (notebook default) or `time` (train earlier steps, test later). No overlap between splits.
- **`features.py` + `model.py`** — features and Isolation Forest are a single scikit-learn `Pipeline`. **Labels are never passed to `fit`** (unsupervised). `AnomalyModel` bundles pipeline + threshold + input columns + categories + feature names so scoring needs nothing external.
- **`evaluate.py`** — evaluated once on the untouched test split; AP, PR AUC, 95% bootstrap CIs, amount-only baseline. Threshold strategies: `max_f1` / `alert_rate` / `fixed`, selected on the validation split.
- **`artifacts.py`** — writes `artifacts/<run_id>/` (`model.joblib`, `metrics.json`, `metadata.json`, `config.yaml`, `pr_curve.png`). Run folder staged under `.<run_id>.partial` and renamed on success, so a crashed run never looks finished. `latest` resolves to the newest finished run.
- **`synthetic.py`** — generates PaySim-like data for tests/smoke.

## Invariants to preserve

- **Only `amount` and `type` are allowed as raw feature columns** — enforced in code via `check_allowed_features` in `config.py` (at config load and again when the model is built), not just config. Balance columns leak the label (PaySim adjusts balances after cancelling fraud), `isFraud` is the label, `isFlaggedFraud` is the simulator's rule, name columns are ids. A test asserts the guard; keep it in code.
- **Reproducibility**: a single `cfg.seed` drives split, forest, and bootstrap. Same config + data + locked env ⇒ identical model and metrics (tested). Deps locked in `uv.lock` for Python 3.12.
- **Threshold is learned per run and saved with the model**, never hardcoded (except `strategy=fixed`).
- **Config is the only knob** — any behavior change should be reachable via `configs/default.yaml` / `--set`, not a code edit, unless it's a genuine bug fix.

## Notes

- `docs/architecture.md` is the AWS/production design (out of scope for the local pipeline).
- Runtime Docker image has no Jupyter/pytest/ruff (dev deps are in the `dev` group).
- joblib artifacts can execute code on load — only load models produced here.
