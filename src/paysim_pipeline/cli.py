"""Command-line entry point: `paysim train`, its separate steps, and `paysim score`."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from paysim_pipeline.artifacts import ModelLoadError, resolve_model_dir
from paysim_pipeline.config import ConfigError, load_config
from paysim_pipeline.data import DataValidationError
from paysim_pipeline.pipeline import run_scoring, run_training
from paysim_pipeline.steps import run_evaluate, run_fit, run_prepare

logger = logging.getLogger(__name__)

# Errors we expect and can explain in one line. Anything else keeps its full traceback.
# OSError covers missing files, a read-only or full disk, and network and HTTP failures.
# Run with --log-level DEBUG to see the traceback of these too.
_EXPECTED_ERRORS = (ConfigError, DataValidationError, ModelLoadError, OSError)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paysim", description="PaySim anomaly detection pipeline."
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    commands = parser.add_subparsers(dest="command", required=True)

    config = argparse.ArgumentParser(add_help=False)
    config.add_argument(
        "--config",
        type=Path,
        # The Docker image sets PAYSIM_CONFIG because its config lives outside the work dir.
        default=Path(os.environ.get("PAYSIM_CONFIG", "configs/default.yaml")),
    )
    overrides = argparse.ArgumentParser(add_help=False)
    overrides.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set model.n_estimators=200 (repeatable).",
    )

    train = commands.add_parser(
        "train", parents=[config, overrides], help="Run the full training pipeline."
    )
    train.add_argument("--run-id", help="Name of the output folder (default: timestamp).")

    prepare = commands.add_parser(
        "prepare", parents=[config, overrides], help="Step 1 of train: validate and split."
    )
    prepare.add_argument("--output", type=Path, required=True)

    fit = commands.add_parser(
        "fit", parents=[overrides], help="Step 2 of train: fit the model and set the threshold."
    )
    fit.add_argument("--data", type=Path, required=True, help="Output folder of prepare.")
    fit.add_argument("--model-dir", type=Path, required=True, help="Where to save the model.")

    evaluate = commands.add_parser("evaluate", help="Step 3 of train: report on the test split.")
    evaluate.add_argument("--data", type=Path, required=True, help="Output folder of prepare.")
    evaluate.add_argument(
        "--model-dir", type=Path, required=True, help="Output folder of fit (or its model.tar.gz)."
    )
    evaluate.add_argument("--output", type=Path, required=True)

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
        elif args.command == "prepare":
            run_prepare(load_config(args.config, args.overrides), args.output)
        elif args.command == "fit":
            run_fit(args.data, args.model_dir, args.overrides)
        elif args.command == "evaluate":
            run_evaluate(args.data, args.model_dir, args.output)
        else:
            model_dir = resolve_model_dir(args.model_dir, args.artifacts_dir)
            run_scoring(model_dir, args.input, args.output)
    except _EXPECTED_ERRORS as exc:
        logger.error("%s", exc)
        logger.debug("Traceback:", exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
