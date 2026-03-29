from __future__ import annotations

import argparse
import json

from .config import PipelineConfig
from .predict import run_prediction_checks
from .train import run_training


def _build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train network traffic anomaly detector.")
    parser.add_argument("--num-samples", type=int, default=6000, help="Number of synthetic samples.")
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "tensorflow", "sklearn"],
        help="Model backend.",
    )
    parser.add_argument("--output-dir", type=str, default="artifacts/latest", help="Artifact directory.")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs (TensorFlow backend).")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (TensorFlow backend).")
    parser.add_argument("--anomaly-ratio", type=float, default=0.35, help="Anomaly percentage in generated data.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def _build_checks_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run labeled prediction checks.")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts/latest", help="Artifact directory.")
    parser.add_argument("--samples-per-case", type=int, default=40, help="Samples per labeled scenario.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional prediction threshold override.")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed for generated check scenarios.")
    return parser


def train_main(argv: list[str] | None = None) -> None:
    args = _build_train_parser().parse_args(argv)
    cfg = PipelineConfig(
        random_seed=args.seed,
        anomaly_ratio=args.anomaly_ratio,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    result = run_training(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        backend=args.backend,
        config=cfg,
    )
    print(json.dumps(result, indent=2))


def checks_main(argv: list[str] | None = None) -> None:
    args = _build_checks_parser().parse_args(argv)
    result = run_prediction_checks(
        artifacts_dir=args.artifacts_dir,
        samples_per_case=args.samples_per_case,
        threshold=args.threshold,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))

