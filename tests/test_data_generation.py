from __future__ import annotations

import numpy as np

from net_traffic_anomaly.config import PipelineConfig
from net_traffic_anomaly.data import generate_dataset


def test_generate_dataset_shapes_and_distribution() -> None:
    cfg = PipelineConfig(random_seed=11, anomaly_ratio=0.35)
    x, y, scenarios = generate_dataset(num_samples=1200, cfg=cfg, seed=cfg.random_seed)

    assert x.shape == (1200, cfg.time_steps, cfg.num_features)
    assert y.shape == (1200,)
    assert scenarios.shape == (1200,)
    assert np.isfinite(x).all()

    anomaly_rate = float(y.mean())
    assert 0.30 <= anomaly_rate <= 0.40

