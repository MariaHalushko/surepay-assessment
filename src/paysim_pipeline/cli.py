"""Command-line entry point: `paysim train` and `paysim score`."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from paysim_pipeline.artifacts import resolve_model_dir
from paysim_pipeline.config import ConfigError, load_config
from paysim_pipeline.data import DataValidationError
from paysim_pipeline.pipeline import run_scoring, run_training

logger = logging.getLogger(__name__)

# Errors we expect and can explain in one line. Anything else keeps its full traceback.
_EXPECTED_ERRORS = (ConfigError, DataValidationError, FileNotFoundError, FileExistsError)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paysim", description="PaySim anomaly detection pipeline."
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Run the full training pipeline.")
    train.add_argument(
        "--config",
        type=Path,
        # The Docker image sets PAYSIM_CONFIG because its config lives outside the work dir.
        default=Path(os.environ.get("PAYSIM_CONFIG", "configs/default.yaml")),
    )
    train.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set model.n_estimators=200 (repeatable).",
    )
    train.add_argument("--run-id", help="Name of the output folder (default: timestamp).")

    score = commands.add_parser("score", help="Score a CSV with a trained model.")
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--model-dir", default="latest", help="Run folder, or 'latest' (default).")
    score.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    return parser


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _configure_logging(args.log_level)
    try:
        if args.command == "train":
            run_training(load_config(args.config, args.overrides), run_id=args.run_id)
        else:
            model_dir = resolve_model_dir(args.model_dir, args.artifacts_dir)
            run_scoring(model_dir, args.input, args.output)
    except _EXPECTED_ERRORS as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
