from __future__ import annotations

from pathlib import Path
import shutil

from net_traffic_anomaly.config import PipelineConfig
from net_traffic_anomaly.predict import run_prediction_checks
from net_traffic_anomaly.train import run_training


def test_prediction_automation_suite_passes() -> None:
    output_dir = Path("artifacts") / "test_prediction_checks"
    if output_dir.exists():
        shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig(
        random_seed=7,
        anomaly_ratio=0.35,
        epochs=6,
        batch_size=64,
    )
    run_training(
        output_dir=output_dir,
        num_samples=2200,
        backend="sklearn",
        config=cfg,
    )
    checks = run_prediction_checks(
        artifacts_dir=output_dir,
        samples_per_case=30,
        seed=2025,
    )

    assert bool(checks["all_checks_passed"]) is True
    scenario_checks = checks["scenario_checks"]
    assert isinstance(scenario_checks, dict)
    assert len(scenario_checks) == 5
