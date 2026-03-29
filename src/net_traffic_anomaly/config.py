from __future__ import annotations

from dataclasses import asdict, dataclass


DEFAULT_FEATURES = (
    "packet_size_bytes",
    "inter_arrival_ms",
    "ttl",
    "src_port",
    "dst_port",
    "tcp_syn_flag",
    "payload_entropy",
    "hop_delta",
)

DEFAULT_ANOMALY_SCENARIOS = (
    "routing_loop",
    "forwarding_blackhole",
    "port_scan_sweep",
    "dns_tunnel_exfiltration",
)


@dataclass(frozen=True)
class PipelineConfig:
    random_seed: int = 42
    time_steps: int = 24
    features: tuple[str, ...] = DEFAULT_FEATURES
    anomaly_scenarios: tuple[str, ...] = DEFAULT_ANOMALY_SCENARIOS
    anomaly_ratio: float = 0.35
    threshold: float = 0.5
    epochs: int = 12
    batch_size: int = 64
    learning_rate: float = 1e-3

    @property
    def num_features(self) -> int:
        return len(self.features)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "PipelineConfig":
        if not data:
            return cls()
        return cls(
            random_seed=int(data.get("random_seed", 42)),
            time_steps=int(data.get("time_steps", 24)),
            features=tuple(data.get("features", DEFAULT_FEATURES)),  # type: ignore[arg-type]
            anomaly_scenarios=tuple(data.get("anomaly_scenarios", DEFAULT_ANOMALY_SCENARIOS)),  # type: ignore[arg-type]
            anomaly_ratio=float(data.get("anomaly_ratio", 0.35)),
            threshold=float(data.get("threshold", 0.5)),
            epochs=int(data.get("epochs", 12)),
            batch_size=int(data.get("batch_size", 64)),
            learning_rate=float(data.get("learning_rate", 1e-3)),
        )

