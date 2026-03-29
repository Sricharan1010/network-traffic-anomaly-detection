# Network Traffic Anomaly Detection System

End-to-end Python project for anomaly detection in network packet flow data using a TensorFlow 1D CNN (with automatic scikit-learn fallback on environments where TensorFlow is unavailable).

## Highlights

- CNN-oriented architecture for packet-sequence anomaly classification.
- Synthetic packet-flow dataset generator with networking-driven scenarios:
  - `routing_loop`
  - `forwarding_blackhole`
  - `port_scan_sweep`
  - `dns_tunnel_exfiltration`
- Automated prediction QA checks against labeled routing/forwarding scenarios.
- Precision-focused evaluation with reproducible metrics output and artifacts.

## Project Structure

```text
src/net_traffic_anomaly/
  config.py          # Pipeline configuration
  data.py            # Synthetic packet dataset generation + splitting
  preprocessing.py   # Sequence scaling helpers
  model.py           # TensorFlow CNN + scikit-learn fallback backend
  metrics.py         # Evaluation metrics and scenario checks
  train.py           # End-to-end training pipeline
  predict.py         # Artifact loading + prediction check automation
  cli.py             # CLI entrypoints
scripts/
  train_model.py
  run_prediction_checks.py
tests/
  test_data_generation.py
  test_training_pipeline.py
  test_prediction_checks.py
```

## Quick Start

Install dependencies (editable install):

```bash
pip install -e .
```

Run training:

```bash
python scripts/train_model.py --num-samples 6000 --backend auto --output-dir artifacts/latest
```

Run prediction automation checks:

```bash
python scripts/run_prediction_checks.py --artifacts-dir artifacts/latest --samples-per-case 40
```

Run tests:

```bash
pytest
```

## TensorFlow Compatibility Note

TensorFlow wheels are not always available for the latest Python releases. This project is TensorFlow-first, but automatically falls back to a scikit-learn classifier when TensorFlow is not installed.

For strict TensorFlow CNN execution, use a Python version that supports your target TensorFlow release (commonly Python 3.10-3.12), then run the same commands above.

## Output Artifacts

Training writes the following files into your output directory:

- `metrics.json` with precision/recall/F1/ROC-AUC and per-scenario performance.
- model artifact (`tensorflow_model.keras` or `sklearn_model.joblib`).
- `scaler.joblib`.
- `prediction_checks.json` after running automated checks.

