# syntax=docker/dockerfile:1

# ---- build stage: resolve and install locked dependencies with uv ----------------------
FROM python:3.12-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first, in their own layer: code changes don't reinstall them.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ---- shared runtime: only the virtualenv and the config, no build tools ---------------
FROM python:3.12-slim-bookworm AS base

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PAYSIM_CONFIG=/app/configs/default.yaml

COPY --from=builder /app/.venv /app/.venv
COPY configs /app/configs

ENTRYPOINT ["paysim"]

# ---- SageMaker jobs: docker build --target sagemaker --platform linux/amd64 . ---------
# Same code and dependencies. Only the user differs: SageMaker mounts /opt/ml owned by root,
# and the job already runs isolated on its own instance.
FROM base AS sagemaker
USER root
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}

# ---- default image: non-root ----------------------------------------------------------
FROM base
RUN useradd --create-home --uid 1000 app && mkdir /workspace && chown app /workspace

# /workspace is where data is read from (or downloaded to) and artifacts are written.
# Mount the project folder here to keep both on the host:
#   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/workspace <image>
WORKDIR /workspace
USER app

# Last, so a new commit only rebuilds this tiny layer.
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}

CMD ["train"]
