# PaySim anomaly detection pipeline

The starter notebook (`paysim_starter.ipynb`) turned into a reproducible training pipeline that runs with one command, locally or in Docker.

The model and features are **unchanged**: Isolation Forest on `amount`, hour of day and one-hot transaction `type`. The work is in structure and correctness: config, data validation, honest evaluation, a model artifact that carries its own features and threshold, tests, and a container.

---

## Quick start

### Docker

```bash
docker build -t paysim-pipeline .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/workspace paysim-pipeline
```

- If `PS_20174392719_1491204439457_log.csv` is in the current folder, it is used.
- If not, the container downloads it there once (about 500 MB) and reuses it on later runs.
- Results are written to `./artifacts/<run_id>/`.

The same two steps are `make docker-build` and `make docker-run`. `make docker-smoke` runs the whole pipeline in the container on a small synthetic file in seconds.

### Local (uv)

```bash
make install             # uv sync --locked: creates .venv with the exact locked versions
make run                 # train: downloads the CSV to the project root if it isn't there
make score               # score the dataset with the latest model
make test                # test suite (under a minute, synthetic data, no download needed)
make notebook            # open the original starter notebook
make help                # all commands
```

`make` is only a shortcut. The underlying commands are `uv run paysim train` and `uv run paysim score ...`.

---

## What the pipeline does

`paysim train` runs these steps and logs each one with its duration:

1. **Get the data**: use the CSV if present, otherwise download it once (written to a temporary name and moved into place only when complete). If `data.sha256` is set, a different file is refused.
2. **Load and validate**: read only the needed columns (`step`, `type`, `amount`, `isFraud`) with explicit dtypes. Check for missing columns, missing values, negative amounts, unknown transaction types and non-binary labels. All problems are reported together.
3. **Split** into train / validation / test (random by default, as in the notebook; `split.strategy=time` trains on earlier hours and tests on later ones). The fraud rate and step range of each split are logged and saved.
4. **Fit** features + Isolation Forest as one scikit-learn `Pipeline` on the train split. **Labels are never passed to `fit`.**
5. **Set the threshold** on the validation split: best F1 (the notebook's rule), or an **alert budget** (flag the top X% of payments; needs no labels), or a fixed value.
6. **Evaluate once** on the untouched test split, with 95% bootstrap intervals and a simple baseline (rank by amount).
7. **Save** the model, metrics, metadata, resolved config and PR curve to `artifacts/<run_id>/`.

`paysim score --input file.csv --output scores.csv` loads a saved model and writes `anomaly_score`, `is_anomaly` and `model_run` (which model scored it) per transaction. It is batch scoring, not a serving API. Features, model and threshold all come from the one model file; loading it needs this package and a compatible scikit-learn (a version mismatch is logged as a warning).

---

## Configuration

Everything you choose lives in [`configs/default.yaml`](configs/default.yaml): data path, URL and fingerprint, feature list, split, model settings, threshold strategy and seed. Any value can be overridden on the command line, so a retrain with different settings needs no code change and no image rebuild:

```bash
uv run paysim train --set split.strategy=time
uv run paysim train --set threshold.strategy=alert_rate --set threshold.alert_rate=0.005
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/workspace paysim-pipeline train --set model.n_estimators=200
```

The config is validated before anything runs. A typo such as `model.n_estimator` is an error, not a silently ignored setting. Only `amount` and `type` are accepted as raw feature columns (plus the hour derived from `step`); the balance columns, the label, the simulator's flag and the account ids are refused in code.

**What the pipeline learns is not hardcoded.** The threshold is set on the validation split in every run and saved with the model, because a fixed number from one dataset would not fit retraining on new data. It can still be pinned with `threshold.strategy=fixed`.

---

## Outputs

```
artifacts/<run_id>/
├── model.joblib     features + Isolation Forest + threshold, loaded as one object
├── metrics.json     test metrics (with 95% intervals and the amount baseline) + threshold selection
├── metadata.json    git commit, data file SHA-256, per-split rows / fraud rate / steps, library versions
├── config.yaml      the fully resolved config (rerun with --config this file)
└── pr_curve.png     precision-recall curve on the test split
```

---

## Results on the full dataset
6,362,620 transactions, 0.13% fraud. Test split: 1,272,524 rows (20%, random, seed 42) with 1,620 fraud cases. Threshold chosen on the validation split. Identical locally and in Docker.

| Metric | Value |
|---|---|
| Average precision (ranking quality) | 0.029, about 23x a random ranking (0.0013) |
| Average precision of ranking by amount only | 0.016 |
| Precision at the threshold | 0.042 (95% interval 0.038 to 0.047) |
| Recall at the threshold | 0.166 (95% interval 0.150 to 0.185) |
| F1 | 0.067 (95% interval 0.060 to 0.075) |
| Share of transactions flagged | 0.50% |
| Full run time | about 30 seconds |

**How to read this.** The model ranks fraud about 1.8x better than simply sorting payments by amount, so the features add something. But at this threshold it raises about 23 false alerts for every fraud it catches, and misses 83% of fraud. That is weak in absolute terms, as expected for an unsupervised model on three features with no account history. Improving the model was out of scope; the numbers are an honest baseline.

**Parity with the notebook.** With no validation split and the threshold fixed at 0.0 (Isolation Forest's own cut-off, what the notebook's `predict()` uses), the pipeline trains the notebook's exact model: precision 0.032, recall 0.125, F1 0.051. The only difference is about 37 test rows whose score is exactly 0.0: `predict()` counts them as normal, the pipeline (`score >= threshold`, the same rule the PR curve uses) as flagged.

**Validation-tuned versus test-tuned.** The notebook's "best" threshold was chosen on the test set and reaches F1 0.062 there (precision 0.168, recall 0.038). The validation-tuned F1 of 0.067 is not better: 0.062 lies inside its 95% interval (0.060 to 0.075), and the models were trained on slightly different rows. The point is that 0.067 is an unbiased estimate. The two thresholds also sit at very different operating points, because the F1 curve is flat; for fraud I would set the threshold from an alert budget (`threshold.strategy=alert_rate`) or from error costs, not from F1.

**Time split.** Training on earlier hours and testing on later ones (`--set split.strategy=time`) is the deployment-like estimate, and it shows three things:

| | Train (steps 1 to 299) | Validation (300 to 354) | Test (355 to 743) |
|---|---|---|---|
| Fraud rate | 0.08% | 0.05% | 0.33% |

- **Drift.** The test period has four times the training fraud rate, so raw metrics are not comparable with the random split. Ranking quality is similar in relative terms: average precision 0.067, about 20x random (23x on the random split).
- **Thresholds don't transfer.** The threshold tuned on the validation period flags only 0.03% of test payments instead of about 0.5% (precision 0.455, recall 0.046, F1 0.084, 95% interval 0.073 to 0.095). In production the threshold has to be re-set on recent traffic, for example as an alert budget, and the alert rate monitored.
- **A simple rule wins on the future period.** Sorting by amount alone reaches average precision 0.081 against the model's 0.067. An unusual payment is not the same as fraud; the next step is a supervised model on the labels with account-history features.
---

## Project structure

```
├── paysim_starter.ipynb        the original starter notebook, unchanged
├── configs/default.yaml        all settings
├── src/paysim_pipeline/
│   ├── config.py               typed config (pydantic), overrides, allowed feature columns
│   ├── data.py                 download, load with dtypes, validation
│   ├── features.py             hour of day + fixed one-hot, as a sklearn transformer
│   ├── split.py                random or time-based train / validation / test, split stats
│   ├── model.py                Pipeline(features, IsolationForest) + AnomalyModel
│   ├── evaluate.py             threshold selection, metrics, bootstrap intervals, PR curve
│   ├── artifacts.py            run folders, save/load, metadata, "latest" run
│   ├── pipeline.py             train and score steps
│   ├── cli.py                  `paysim train` / `paysim score`
│   └── synthetic.py            small fake PaySim file for tests and smoke runs
├── tests/                      unit, end-to-end, reproducibility and parity tests
├── Dockerfile                  two-stage uv build, non-root runtime
├── Makefile                    command shortcuts
├── .github/workflows/ci.yml    lint + tests + image build (checks only, no deployment)
├── pyproject.toml / uv.lock    dependencies, exact versions locked (Python 3.12)
└── docs/architecture.md        Part 2: AWS design (diagram: .png, source: .svg)
```

---

## Changes from the notebook, and why

| Notebook | Problem | Pipeline |
|---|---|---|
| Threshold picked by best F1 **on the test set**, then F1 reported on the same test set | The reported F1 is optimistic: the threshold was fitted to the data it is graded on | Threshold set on a separate validation split, test used once for the report |
| `pickle.dump(clf)` saves only the forest | The tuned threshold and the feature definitions are lost. Whoever loads the model gets `contamination=0.005`'s cut-off instead | One artifact holds features, model and threshold, plus metadata |
| `pd.get_dummies(df['type'])` | The columns depend on which types appear in the data. A batch without `DEBIT` gives a different column layout and silently wrong scores | `OneHotEncoder` with a fixed category list inside the saved pipeline |
| Features built outside the model | Scoring code must repeat them exactly (training/serving skew) | Features are part of the scikit-learn `Pipeline` that is saved |
| `df[feature_cols].values` | Mixing float and bool columns produces an `object` array: slow and memory heavy on 6.4M rows | Explicit dtypes; loads 4 columns instead of 11 |
| No checks on the input | A wrong file fails deep inside sklearn, or not at all | Validation step with clear errors; optional file fingerprint |
| Leaky columns avoided by convention | Nothing stops someone from adding a balance column later | Only `amount` and `type` are accepted as features, in code; a test checks it |
| `warnings.filterwarnings('ignore')`, `print`, `plt.show()` | Hides problems; doesn't work headless | Warnings kept, `logging`, plots saved to file |
| `jupyterlab` in the main dependencies | Ends up in the production image | Moved to the dev group; runtime image has no Jupyter, pytest or ruff |

---

## Key decisions

- **Model and features unchanged, as the brief asks.** Only what would be a bug in production was changed, and one config setting reproduces the notebook exactly (see Parity).
- **Random split by default.** It matches the notebook, so results can be compared. PaySim is a time series, so `split.strategy=time` is available and is the more realistic test of a model that scores future transactions. Holding out a validation split costs the model nothing: Isolation Forest builds each tree from 256 sampled rows.
- **Parity with the notebook is tested.** With `split.validation_size=0` and a fixed threshold, the pipeline trains on exactly the notebook's rows, and `test_parity_with_the_starter_notebook` asserts the test scores are **identical**. `validation_size=0` is only allowed with a fixed threshold, so the test set can never be used for tuning.
- **Reproducible.** One seed drives the split, the forest and the bootstrap; dependencies are locked in `uv.lock` for Python 3.12; each run records the data file's SHA-256 and the git commit (marked `-dirty` if there were uncommitted changes). A test trains twice and asserts identical metrics and scores; local and Docker runs give identical numbers.
- **Data is not baked into the image.** The image holds code and dependencies only; data is mounted or downloaded at run time. This keeps the image small, lets the same image retrain on new data without a rebuild, and keeps data out of the image registry.
- **Plain Python + argparse + Makefile.** No orchestration framework (Airflow, Kedro) or tracking server (MLflow) for a single linear pipeline that runs on one machine. Each run folder records what produced the model. Orchestration and tracking belong in the AWS design.
- **Container.** Two-stage build: uv installs the locked dependencies in a builder stage; the runtime stage holds only the virtualenv and config and runs as a non-root user. The git commit is stamped in the last layer, so a new commit rebuilds almost nothing.
- **Joblib artifact.** Simple and standard for scikit-learn. Like pickle, it can execute code when loaded, so only load models you produced (`skops` would be the safer format for sharing).

---

## Tests

`make test` runs 48 tests in under a minute on a synthetic PaySim-like file, so no download is needed:

- config: overrides, typos rejected, only allowed feature columns, threshold rules
- data: column subset, every validation rule, unparseable values, download (plain CSV, zip, HTML error page)
- features and split: notebook column names and order, stable one-hot columns, hour, no overlap between splits, time ordering, empty splits
- evaluation: both threshold strategies, too few frauds to tune, metric consistency, bootstrap intervals
- end to end: all artifacts written, **same config gives identical results**, **shuffled labels give identical scores** (through the full training command), wrong data fingerprint refused, `latest` picks the newest finished run, CLI train then score, clear errors for bad input, **parity with the notebook**

---

## What I left out, and what I would do next

Left out on purpose (out of scope per the brief): new features, model tuning, a serving API, cloud services, deployment.

Next steps with more time:

- **A supervised model.** The labels exist; gradient boosting on them, with account-history features, would beat an unsupervised forest by a wide margin. The forest can stay as a second signal for new fraud patterns.
- **Experiment tracking**: log runs to MLflow (or SageMaker Experiments) instead of folders only.
- **Data contract**: a schema library (pandera / Great Expectations) once there are more rules than the current handful.
- **Faster loads**: convert the CSV to Parquet once and read that; at larger scale, process in a distributed engine (see Part 2).
- **Several seeds** next to the bootstrap, to show how much the model itself varies between trainings.
- **Image publishing**: push to a registry from CI on each tagged release, and pin base images by digest.
- **Type checking**: add mypy to CI.
