from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .config import PipelineConfig
from .data import NORMAL_SCENARIO, generate_samples_for_scenario
from .metrics import evaluate_predictions
from .model import AnomalyClassifier, load_classifier
from .preprocessing import transform_sequences

AUTOMATION_CASES = (
    ("normal_web_flow", NORMAL_SCENARIO),
    ("routing_loop_case", "routing_loop"),
    ("forwarding_blackhole_case", "forwarding_blackhole"),
    ("port_scan_case", "port_scan_sweep"),
    ("dns_tunnel_case", "dns_tunnel_exfiltration"),
)


def load_pipeline(artifacts_dir: str | Path) -> tuple[PipelineConfig, object, AnomalyClassifier, dict[str, object]]:
    artifacts_path = Path(artifacts_dir)
    metrics_path = artifacts_path / "metrics.json"
    if not metrics_path.exists():
        msg = f"Could not find metrics file: {metrics_path}"
        raise FileNotFoundError(msg)

    metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
    cfg = PipelineConfig.from_dict(metadata.get("config", {}))
    backend = str(metadata["backend"])

    artifact_meta = metadata.get("artifacts", {})
    model_name = str(artifact_meta.get("model", ""))
    scaler_name = str(artifact_meta.get("scaler", "scaler.joblib"))
    model_path = artifacts_path / model_name
    scaler_path = artifacts_path / scaler_name

    scaler = joblib.load(scaler_path)
    classifier = load_classifier(cfg=cfg, backend=backend, model_path=model_path)
    return cfg, scaler, classifier, metadata


def _build_labeled_qa_suite(
    cfg: PipelineConfig,
    samples_per_case: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    case_names: list[str] = []
    for idx, (case_name, scenario_name) in enumerate(AUTOMATION_CASES):
        x_case, y_case, _ = generate_samples_for_scenario(
            scenario=scenario_name,
            count=samples_per_case,
            cfg=cfg,
            seed=seed + idx,
        )
        x_all.append(x_case)
        y_all.append(y_case)
        case_names.extend([case_name] * samples_per_case)
    return (
        np.concatenate(x_all, axis=0),
        np.concatenate(y_all, axis=0),
        np.array(case_names, dtype=object),
    )


def run_prediction_checks(
    artifacts_dir: str | Path,
    samples_per_case: int = 40,
    threshold: float | None = None,
    seed: int = 1337,
) -> dict[str, object]:
    cfg, scaler, classifier, metadata = load_pipeline(artifacts_dir=artifacts_dir)
    final_threshold = cfg.threshold if threshold is None else threshold

    x_suite, y_suite, case_names = _build_labeled_qa_suite(
        cfg=cfg,
        samples_per_case=samples_per_case,
        seed=seed,
    )
    x_scaled = transform_sequences(x_suite, scaler)
    y_prob = classifier.predict_proba(x_scaled)
    y_pred = (y_prob >= final_threshold).astype(np.int64)

    overall = evaluate_predictions(y_true=y_suite, y_prob=y_prob, threshold=final_threshold)
    scenario_checks: dict[str, dict[str, float | int | bool]] = {}
    pass_flags: list[bool] = []

    for case_name, scenario_name in AUTOMATION_CASES:
        mask = case_names == case_name
        expected_label = 0 if scenario_name == NORMAL_SCENARIO else 1
        anomaly_rate = float(y_pred[mask].mean())
        if expected_label == 0:
            passed = anomaly_rate <= 0.20
        else:
            passed = anomaly_rate >= 0.80
        pass_flags.append(passed)
        scenario_checks[case_name] = {
            "scenario": scenario_name,
            "samples": int(mask.sum()),
            "expected_label": expected_label,
            "predicted_anomaly_rate": anomaly_rate,
            "pass": passed,
        }

    result: dict[str, object] = {
        "backend": metadata["backend"],
        "threshold": float(final_threshold),
        "overall_metrics": overall,
        "scenario_checks": scenario_checks,
        "all_checks_passed": bool(all(pass_flags)),
    }

    output_path = Path(artifacts_dir) / "prediction_checks.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

