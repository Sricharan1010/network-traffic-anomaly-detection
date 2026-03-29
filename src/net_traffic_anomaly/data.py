from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from .config import PipelineConfig

NORMAL_SCENARIO = "normal"


@dataclass
class DatasetSplit:
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    scenario_train: np.ndarray
    scenario_val: np.ndarray
    scenario_test: np.ndarray


def _clip(arr: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    return np.clip(arr, min_value, max_value).astype(np.float32)


def _normal_sequence(rng: np.random.Generator, cfg: PipelineConfig) -> np.ndarray:
    t = cfg.time_steps
    packet_size = _clip(rng.normal(700, 110, t), 60, 1500)
    inter_arrival = _clip(rng.gamma(shape=2.0, scale=1.1, size=t), 0.02, 20)
    ttl = _clip(rng.normal(63, 2.4, t), 10, 128)
    src_port = _clip(rng.integers(1024, 65535, t).astype(np.float32), 1, 65535)
    dst_port = _clip(rng.choice([80, 443, 53, 22, 123], size=t, p=[0.4, 0.37, 0.14, 0.05, 0.04]).astype(np.float32), 1, 65535)
    syn_flag = _clip(rng.binomial(1, 0.08, t).astype(np.float32), 0, 1)
    entropy = _clip(rng.normal(4.7, 0.45, t), 0.0, 8.5)
    hop_delta = _clip(rng.normal(1.2, 0.22, t), 0, 10)
    return np.stack([packet_size, inter_arrival, ttl, src_port, dst_port, syn_flag, entropy, hop_delta], axis=1)


def _routing_loop_sequence(rng: np.random.Generator, cfg: PipelineConfig) -> np.ndarray:
    t = cfg.time_steps
    trend = np.linspace(0, 42, t, dtype=np.float32)
    packet_size = _clip(rng.normal(920, 150, t), 120, 1500)
    inter_arrival = _clip(rng.gamma(shape=2.8, scale=2.1, size=t) + 2.0, 0.1, 45)
    ttl = _clip(64 - trend + rng.normal(0, 1.8, t), 1, 80)
    src_port = _clip(rng.integers(1024, 65535, t).astype(np.float32), 1, 65535)
    dst_port = _clip(rng.choice([443, 80], size=t, p=[0.75, 0.25]).astype(np.float32), 1, 65535)
    syn_flag = _clip(rng.binomial(1, 0.42, t).astype(np.float32), 0, 1)
    entropy = _clip(rng.normal(5.8, 0.4, t), 0.0, 8.5)
    hop_delta = _clip(rng.normal(6.2, 0.9, t), 0, 15)
    return np.stack([packet_size, inter_arrival, ttl, src_port, dst_port, syn_flag, entropy, hop_delta], axis=1)


def _forwarding_blackhole_sequence(rng: np.random.Generator, cfg: PipelineConfig) -> np.ndarray:
    t = cfg.time_steps
    decay = np.linspace(0, 12, t, dtype=np.float32)
    packet_size = _clip(rng.normal(560, 200, t), 60, 1400)
    inter_arrival = _clip(rng.gamma(shape=3.2, scale=3.8, size=t) + 5.5, 0.2, 80)
    ttl = _clip(rng.normal(25, 4.0, t) - decay, 1, 80)
    src_port = _clip(rng.integers(1024, 65535, t).astype(np.float32), 1, 65535)
    dst_port = _clip(rng.choice([80, 443, 8080], size=t, p=[0.55, 0.35, 0.1]).astype(np.float32), 1, 65535)
    syn_flag = _clip(rng.binomial(1, 0.55, t).astype(np.float32), 0, 1)
    entropy = _clip(rng.normal(4.2, 0.5, t), 0.0, 8.5)
    hop_delta = _clip(rng.normal(0.35, 0.2, t), 0, 4)
    return np.stack([packet_size, inter_arrival, ttl, src_port, dst_port, syn_flag, entropy, hop_delta], axis=1)


def _port_scan_sequence(rng: np.random.Generator, cfg: PipelineConfig) -> np.ndarray:
    t = cfg.time_steps
    packet_size = _clip(rng.normal(130, 28, t), 40, 400)
    inter_arrival = _clip(rng.gamma(shape=1.2, scale=0.6, size=t) + 0.05, 0.01, 5)
    ttl = _clip(rng.normal(61, 2.5, t), 1, 128)
    src_port = _clip(rng.integers(30000, 65535, t).astype(np.float32), 1, 65535)
    dst_port = _clip(np.linspace(50, 60000, t, dtype=np.float32) + rng.normal(0, 90, t), 1, 65535)
    syn_flag = _clip(rng.binomial(1, 0.95, t).astype(np.float32), 0, 1)
    entropy = _clip(rng.normal(2.2, 0.25, t), 0.0, 8.5)
    hop_delta = _clip(rng.normal(1.05, 0.2, t), 0, 5)
    return np.stack([packet_size, inter_arrival, ttl, src_port, dst_port, syn_flag, entropy, hop_delta], axis=1)


def _dns_tunnel_sequence(rng: np.random.Generator, cfg: PipelineConfig) -> np.ndarray:
    t = cfg.time_steps
    packet_size = _clip(rng.normal(1120, 120, t), 300, 1500)
    inter_arrival = _clip(rng.gamma(shape=2.2, scale=1.1, size=t) + 0.4, 0.02, 15)
    ttl = _clip(rng.normal(58, 3.5, t), 1, 128)
    src_port = _clip(rng.integers(1024, 65535, t).astype(np.float32), 1, 65535)
    dst_port = _clip(rng.choice([53, 5353], size=t, p=[0.93, 0.07]).astype(np.float32), 1, 65535)
    syn_flag = _clip(rng.binomial(1, 0.04, t).astype(np.float32), 0, 1)
    entropy = _clip(rng.normal(7.7, 0.35, t), 0.0, 8.5)
    hop_delta = _clip(rng.normal(1.5, 0.25, t), 0, 6)
    return np.stack([packet_size, inter_arrival, ttl, src_port, dst_port, syn_flag, entropy, hop_delta], axis=1)


SCENARIO_GENERATORS = {
    NORMAL_SCENARIO: _normal_sequence,
    "routing_loop": _routing_loop_sequence,
    "forwarding_blackhole": _forwarding_blackhole_sequence,
    "port_scan_sweep": _port_scan_sequence,
    "dns_tunnel_exfiltration": _dns_tunnel_sequence,
}


def generate_samples_for_scenario(
    scenario: str,
    count: int,
    cfg: PipelineConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if scenario not in SCENARIO_GENERATORS:
        msg = f"Unknown scenario: {scenario}"
        raise ValueError(msg)
    rng = np.random.default_rng(cfg.random_seed if seed is None else seed)
    generator = SCENARIO_GENERATORS[scenario]
    x = np.stack([generator(rng, cfg) for _ in range(count)], axis=0).astype(np.float32)
    y = np.full(count, 0 if scenario == NORMAL_SCENARIO else 1, dtype=np.int64)
    scenarios = np.full(count, scenario, dtype=object)
    return x, y, scenarios


def generate_dataset(
    num_samples: int,
    cfg: PipelineConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if num_samples < 20:
        msg = "num_samples must be >= 20"
        raise ValueError(msg)

    rng = np.random.default_rng(cfg.random_seed if seed is None else seed)
    num_anomalies = max(1, int(num_samples * cfg.anomaly_ratio))
    num_normals = num_samples - num_anomalies

    anomaly_scenarios = rng.choice(cfg.anomaly_scenarios, size=num_anomalies, replace=True)
    scenarios = np.concatenate(
        [
            np.full(num_normals, NORMAL_SCENARIO, dtype=object),
            anomaly_scenarios.astype(object),
        ]
    )
    rng.shuffle(scenarios)

    x = np.stack([SCENARIO_GENERATORS[str(s)](rng, cfg) for s in scenarios], axis=0).astype(np.float32)
    y = np.where(scenarios == NORMAL_SCENARIO, 0, 1).astype(np.int64)
    return x, y, scenarios


def stratified_train_val_test_split(
    x: np.ndarray,
    y: np.ndarray,
    scenarios: np.ndarray,
    seed: int,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> DatasetSplit:
    if not (0 < val_size < 0.5 and 0 < test_size < 0.5):
        msg = "val_size and test_size must each be between 0 and 0.5"
        raise ValueError(msg)
    if val_size + test_size >= 0.8:
        msg = "Combined val/test size is too large"
        raise ValueError(msg)

    x_temp, x_test, y_temp, y_test, scenario_temp, scenario_test = train_test_split(
        x,
        y,
        scenarios,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )
    relative_val_size = val_size / (1.0 - test_size)
    x_train, x_val, y_train, y_val, scenario_train, scenario_val = train_test_split(
        x_temp,
        y_temp,
        scenario_temp,
        test_size=relative_val_size,
        stratify=y_temp,
        random_state=seed,
    )
    return DatasetSplit(
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        scenario_train=scenario_train,
        scenario_val=scenario_val,
        scenario_test=scenario_test,
    )

