from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from .config import PipelineConfig
from .data import generate_dataset, stratified_train_val_test_split
from .metrics import evaluate_predictions, evaluate_scenarios
from .model import TF_AVAILABLE, build_classifier
from .preprocessing import fit_sequence_scaler, transform_sequences

try:
    import tensorflow as tf
except Exception:  # pragma: no cover - environment dependent
    tf = None


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if TF_AVAILABLE and tf is not None:
        tf.keras.utils.set_random_seed(seed)


def run_training(
    output_dir: str | Path,
    num_samples: int = 6000,
    backend: str = "auto",
    config: PipelineConfig | None = None,
) -> dict[str, object]:
    cfg = config or PipelineConfig()
    _set_seed(cfg.random_seed)

    x, y, scenarios = generate_dataset(num_samples=num_samples, cfg=cfg, seed=cfg.random_seed)
    split = stratified_train_val_test_split(
        x=x,
        y=y,
        scenarios=scenarios,
        seed=cfg.random_seed,
    )

    scaler = fit_sequence_scaler(split.x_train)
    x_train = transform_sequences(split.x_train, scaler)
    x_val = transform_sequences(split.x_val, scaler)
    x_test = transform_sequences(split.x_test, scaler)

    classifier = build_classifier(cfg=cfg, backend=backend)
    history = classifier.fit(
        x_train=x_train,
        y_train=split.y_train,
        x_val=x_val,
        y_val=split.y_val,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
    )

    y_prob = classifier.predict_proba(x_test)
    y_pred = (y_prob >= cfg.threshold).astype(np.int64)
    metrics = evaluate_predictions(y_true=split.y_test, y_prob=y_prob, threshold=cfg.threshold)
    scenario_metrics = evaluate_scenarios(
        y_true=split.y_test,
        y_pred=y_pred,
        scenario_labels=split.scenario_test,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    model_path = classifier.save(output)
    scaler_path = output / "scaler.joblib"
    joblib.dump(scaler, scaler_path)

    report: dict[str, object] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": classifier.backend_name,
        "num_samples": num_samples,
        "config": cfg.to_dict(),
        "metrics": metrics,
        "scenario_metrics": scenario_metrics,
        "history": history,
        "artifacts": {
            "model": model_path.name,
            "scaler": scaler_path.name,
        },
    }

    metrics_path = output / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

