from __future__ import annotations

from pathlib import Path
import shutil

from net_traffic_anomaly.config import PipelineConfig
from net_traffic_anomaly.train import run_training


def test_training_pipeline_precision_target() -> None:
    output_dir = Path("artifacts") / "test_training_pipeline"
    if output_dir.exists():
        shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig(
        random_seed=123,
        anomaly_ratio=0.35,
        epochs=8,
        batch_size=64,
    )
    report = run_training(
        output_dir=output_dir,
        num_samples=2600,
        backend="sklearn",
        config=cfg,
    )

    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    assert float(metrics["precision"]) >= 0.95
    assert float(metrics["recall"]) >= 0.90
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "scaler.joblib").exists()
