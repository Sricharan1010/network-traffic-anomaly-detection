from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float | int | list[list[int]]]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "support": int(y_true.shape[0]),
        "confusion_matrix": confusion_matrix(y_true, y_pred).astype(int).tolist(),
    }


def evaluate_scenarios(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scenario_labels: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    results: dict[str, dict[str, float | int]] = {}
    for scenario in sorted({str(name) for name in scenario_labels}):
        mask = scenario_labels == scenario
        expected = y_true[mask]
        predicted = y_pred[mask]
        results[scenario] = {
            "samples": int(mask.sum()),
            "expected_anomaly_rate": float(expected.mean()) if expected.size else 0.0,
            "predicted_anomaly_rate": float(predicted.mean()) if predicted.size else 0.0,
            "accuracy": float(accuracy_score(expected, predicted)) if expected.size else 0.0,
        }
    return results

