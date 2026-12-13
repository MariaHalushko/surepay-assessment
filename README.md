# PaySim anomaly detection pipeline

The starter notebook (`paysim_starter.ipynb`) as a reproducible training pipeline that runs with one command, locally or in Docker.

The model and features are **unchanged**: Isolation Forest on `amount`, hour of day and one-hot `type`. The work is in structure and correctness. The AWS design (Part 2) is in [docs/architecture.md](docs/architecture.md).

## Quick start

**Docker** (the project folder is mounted, so data and results stay on your machine):

```bash
make docker-build        # docker build --build-arg GIT_COMMIT=$(git describe --always --dirty) -t paysim-pipeline .
make docker-run          # docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/workspace paysim-pipeline
```

Without the `-v` mount the run works, but its results are deleted with the container.

**Local** (needs [uv](https://docs.astral.sh/uv/)):

```bash
make install             # exact locked versions into .venv
make run                 # uv run paysim train
make score               # score the dataset with the latest model
make test                # tests on synthetic data, no download
make help                # all commands
```

If `PS_20174392719_1491204439457_log.csv` is not in the project root, it is downloaded once (about 500 MB). `make smoke` and `make docker-smoke` run everything on a small synthetic file in seconds.

## What it does

| Step | Separate command | What happens |
|---|---|---|
| 1 | `paysim prepare` | Get the data, check it, split it into train, validation and test |
| 2 | `paysim fit` | Fit features + forest on train **without labels**; set the threshold on validation |
| 3 | `paysim evaluate` | Report once on the untouched test split |

`paysim train` runs all three. The separate commands exist so an orchestrator can run and retry each step. `make sagemaker-smoke` runs them in three containers with SageMaker's `/opt/ml` folder layout and checks that the metrics equal those of `paysim train`. That is a local simulation: nothing has run on AWS. `make sagemaker-build` builds the `linux/amd64` image to push.

Input can be a CSV, a Parquet file, or a folder of Parquet files as Spark writes them. `paysim score --input file.csv --output scores.csv` scores a file in batch with a saved model.

Each run writes `artifacts/<run_id>/`:

```
model.joblib     features + forest + threshold, loaded as one object
metrics.json     test metrics, 95% intervals, amount baseline, threshold selection
metadata.json    git commit, data SHA-256, split statistics, library versions
config.yaml      the full config (rerun with --config this file)
pr_curve.png     precision-recall curve on the test split
```

All settings are in [`configs/default.yaml`](configs/default.yaml) and can be overridden without a code change or image rebuild. Typos and impossible values are refused before any data is read:

```bash
uv run paysim train --set split.strategy=time --set model.n_estimators=200
```

## Results on the full dataset

6,362,620 transactions, 0.13% fraud. Test split: 1,272,524 random rows with 1,620 frauds.

| Test metric | Model | Sort by amount only |
|---|---|---|
| Average precision (random ranking = 0.0013) | 0.029 | 0.016 |
| Precision, flagging 0.50% of payments | 0.042 | 0.041 |
| Recall | 0.166 | 0.160 |
| F1 | 0.067 (95% interval 0.060 to 0.075) | 0.065 |

A run takes about 30 seconds on a laptop. Local and Docker runs give the same model metrics; the interval ends can differ in the fourth decimal between operating systems.

**How to read this**

- **The model ranks better than amount alone, but at this threshold they tie.** Its advantage is mostly at the very top of the ranking. It raises about 23 false alerts per fraud caught and misses 83% of fraud: weak, as expected for an unsupervised model on three features. Improving it was out of scope.
- **The result depends on the random seed more than the interval suggests.** The interval covers test-set sampling only. Over 16 forest seeds, F1 was 0.066 ± 0.009, precision 0.050 ± 0.017 and average precision 0.028 ± 0.005. The model beat amount on average precision in 16 of 16.
- **Fraud comes in pairs** (a transfer, then a cash-out of the same amount). In the random split, 62% of test frauds have their twin in train. Labels never reach this model, so I expect little effect, but a supervised model would need a time or grouped split.

**Time split** (`--set split.strategy=time`, train on earlier hours, test on later ones) is closer to real use:

- **Amount alone wins on future data:** average precision 0.081 against 0.067, and better in 14 of 16 seeds. An unusual payment is not the same as fraud.
- **The fraud rate rises from 0.08% to 0.33%,** not because fraud increases (it stays around 11 per hour) but because normal traffic drops from about 13,500 to 3,300 payments per hour.
- **Max-F1 is an unstable way to pick a threshold.** Here it flags 0.03% of payments, on the random split 0.5%. An alert budget (`threshold.strategy=alert_rate`) is easier to defend, but it drifts too: 0.5% set on validation flags only 0.25% of the test period. In production it must be re-set on recent traffic.

## What changed from the notebook, and why

| Notebook | Problem | Pipeline |
|---|---|---|
| Threshold tuned on the test set, then F1 reported on it | Optimistic F1 | Tuned on a validation split; test used once |
| Saves only the forest | Threshold and feature code are lost | One file holds features, model and threshold |
| `pd.get_dummies` | Columns depend on the types present in a batch | Fixed category list inside the model |
| Leaky columns avoided by convention | Anyone can add one later | Only `amount` and `type` are accepted, enforced in code |
| No input checks | Wrong files fail late or not at all | Validation that reports all problems together |
| `jupyterlab` in main dependencies | Ends up in production | Dev group only |

**Parity.** `test_parity_with_the_starter_notebook` runs the real notebook's cells and the pipeline with the same settings, and requires identical scores. On the full dataset they are identical too. The only difference is 37 test rows with a score of exactly 0.0, which `predict()` calls normal and the pipeline (`score >= threshold`) flags.

## Key decisions

- **Random split by default,** to stay comparable with the notebook. The time split is one setting away.
- **Labels are used for two things only:** setting the max-F1 threshold on validation, and the final report. `alert_rate` needs no labels at all.
- **Reproducible:** one seed, locked dependencies, and the data hash and git commit stored with every run.
- **No half results:** downloads, run folders and score files are written under a temporary name and moved into place when complete.
- **No orchestrator or tracking server** for one linear pipeline on one machine. That belongs in the AWS design.
- **Data is not in the image.** It is mounted or downloaded, so the same image can retrain on new data.
- **Joblib can run code when loaded,** so only load models you produced.

## Tests

The suite has unit, failure (dropped downloads, full disk, corrupt files), end-to-end and notebook-parity tests. I checked it with mutation testing: 162 deliberate bugs were put into the code one at a time, and the tests caught 158. Three of the other four do not change behaviour; the last one stores amounts with less precision. CI runs lint, tests and both containers.

## Left out, and next steps

Out of scope per the brief: new features, model tuning, a serving API, cloud deployment.

- A supervised model with account-history features, evaluated on a time split.
- Scoring in chunks. The whole file is held in memory now: fine for millions of rows, not for terabytes.
- Type checking and images pinned by digest in CI.

## Data and licence

PaySim is a synthetic dataset by E. A. Lopez-Rojas, A. Elmir and S. Axelsson, "PaySim: A financial mobile money simulator for fraud detection", EMSS, Larnaca, Cyprus, 2016. Source: [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1). Licence: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The dataset is not included in this repository.
