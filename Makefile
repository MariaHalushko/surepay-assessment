.DEFAULT_GOAL := help
.PHONY: help install run score test lint format check notebook sample-data smoke docker-build docker-run docker-smoke sagemaker-build sagemaker-smoke clean

DATA_FILE   ?= PS_20174392719_1491204439457_log.csv
IMAGE       ?= paysim-pipeline
# Commit stamped into the image and every run's metadata ("-dirty" = uncommitted changes).
GIT_COMMIT  := $(shell git describe --always --dirty 2>/dev/null || echo unknown)
# Run the container as the current user so files it writes on the host are yours.
DOCKER_USER := $(shell id -u):$(shell id -g)
DOCKER_RUN  := docker run --rm --user $(DOCKER_USER) -v "$(CURDIR)":/workspace

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install: ## Create .venv with locked dependencies (incl. dev tools)
	uv sync --locked

run: ## Run the full training pipeline locally (downloads the data if missing)
	uv run paysim train

score: ## Score the dataset with the latest trained model
	uv run paysim score --input $(DATA_FILE) --output artifacts/scores.csv

test: ## Run the test suite
	uv run pytest

lint: ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-format the code
	uv run ruff format .
	uv run ruff check --fix .

check: lint test ## Lint and tests (CI also builds the Docker image)

notebook: ## Open the original starter notebook in JupyterLab
	uv run jupyter lab paysim_starter.ipynb

sample-data: ## Write a small synthetic PaySim-like file to data/sample.csv
	uv run python -m paysim_pipeline.synthetic --rows 50000 --out data/sample.csv

smoke: sample-data ## Full pipeline on the synthetic sample (seconds)
	uv run paysim train --set data.path=data/sample.csv --set data.source_url=null --set data.sha256=null

docker-build: ## Build the Docker image
	docker build --build-arg GIT_COMMIT=$(GIT_COMMIT) -t $(IMAGE) .

docker-run: ## Run the full pipeline in Docker (project folder mounted as /workspace)
	$(DOCKER_RUN) $(IMAGE) train

docker-smoke: ## Run the pipeline in Docker on synthetic data (no uv needed on the host)
	$(DOCKER_RUN) --entrypoint python $(IMAGE) -m paysim_pipeline.synthetic --out data/sample.csv
	$(DOCKER_RUN) $(IMAGE) train --set data.path=data/sample.csv --set data.source_url=null --set data.sha256=null

sagemaker-build: ## Build the image to push for SageMaker jobs (linux/amd64)
	docker build --platform linux/amd64 --target sagemaker --build-arg GIT_COMMIT=$(GIT_COMMIT) -t $(IMAGE):sagemaker .

# Uses this machine's own architecture: pyarrow crashes in the amd64 emulator on Apple Silicon.
sagemaker-smoke: ## Run each step in its own container with SageMaker's folder layout (no AWS)
	docker build --target sagemaker --build-arg GIT_COMMIT=$(GIT_COMMIT) -t $(IMAGE):sagemaker-smoke .
	./scripts/sagemaker_smoke.sh $(IMAGE):sagemaker-smoke

clean: ## Remove artifacts and caches (keeps the dataset)
	rm -rf artifacts .pytest_cache .ruff_cache data/sample.csv
