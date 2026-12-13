# PaySim anomaly detection pipeline

The starter notebook, rebuilt as a one-command training pipeline with the same model and features: an Isolation Forest on amount, hour of day and transaction type. Part 2, the AWS design: [docs/architecture.md](docs/architecture.md).

## Prerequisites

- `make`, and either [uv](https://docs.astral.sh/uv/) or Docker.
- The PaySim CSV (`PS_20174392719_1491204439457_log.csv`) in the project root. If missing, the first run downloads it (500 MB). After that, a run takes about 30 seconds.

## Quick start

With uv:

```bash
make install
make run     # train and evaluate, results in artifacts/<run_id>/
make score   # score the CSV into artifacts/scores.csv
make test
```

With Docker:

```bash
make docker-build
make docker-run
```

For a quick check on synthetic data, use `make smoke` (or `make docker-smoke` after the build). `make score` uses the newest model, so after a smoke run, repeat `make run`.

Change any setting in [configs/default.yaml](configs/default.yaml) with `--set`:

```bash
uv run paysim train --set split.strategy=time
```

The Docker image contains its own copy of this file, so use `--set` there too:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/workspace paysim-pipeline train --set split.strategy=time
```

To train on another CSV or Parquet file, set `data.path`, `data.sha256=null` and `data.source_url=null`. To score one: `uv run paysim score --input <file> --output <scores.csv>`.

## What it does

| Step | What happens |
|---|---|
| `paysim prepare` | Check and split the data |
| `paysim fit` | Train without labels; set the threshold on validation |
| `paysim evaluate` | Report on the test split |

`paysim train` runs all three and writes the model, metrics, plot, config and run metadata to `artifacts/<run_id>/`. For single steps, see `uv run paysim <step> --help`.

## Results in brief

| Random test split | Model | Sort by amount only |
|---|---|---|
| Average precision (ranking quality, best 1) | 0.029 | 0.016 |
| Precision (share of flagged payments that are fraud) | 0.042 | 0.041 |
| Recall (share of fraud that is flagged) | 0.166 | 0.160 |

The model ranks better, but at its chosen threshold (0.50% flagged) the two are almost equal. On a time split (train on earlier hours, test on later ones), amount alone is better. Details: [docs/results.md](docs/results.md).

## What changed from the notebook

| Notebook | Problem | Pipeline |
|---|---|---|
| Tunes the threshold on the test set | F1 looks too good | Tunes on validation |
| Saves only the forest | Threshold and feature code lost | One file holds all three |
| `pd.get_dummies` | Columns vary with the data | Fixed columns |
| Avoids balance columns by convention | They leak the label; easy to add | Code refuses them |
| No input checks | Bad files fail late | Checks the data first |

## Key decisions

- **Random split by default,** to stay comparable with the notebook.
- **Repeatable runs.** One seed, locked dependencies.
- **No half results.** `train` and `score` write under a temporary name and rename at the end. Single steps write directly to their output folder; if one fails, ignore what is there.
- **No orchestrator or tracking server.** One pipeline on one machine needs neither.
- **Load only models you trained.** Model files can run code.

## Tests

Tests use synthetic data; one compares against the real notebook. CI runs lint, tests, the Docker image, and the three steps in a SageMaker-style container (`make sagemaker-smoke`, no AWS needed).

## Left out, and next steps

Left out, as the assignment allows: new features, model tuning, serving and deployment. Next:

- Supervised model with account history, on a time split.
- Scoring in chunks; today the file must fit in memory.
- Type checking and exact Docker base image versions.

## Data

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)): E. A. Lopez-Rojas, A. Elmir and S. Axelsson, "PaySim: A financial mobile money simulator for fraud detection", EMSS, Larnaca, Cyprus, 2016.
