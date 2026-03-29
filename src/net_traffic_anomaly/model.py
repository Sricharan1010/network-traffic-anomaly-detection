from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .config import PipelineConfig
from .preprocessing import flatten_sequences

try:
    import tensorflow as tf

    TF_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    tf = None
    TF_AVAILABLE = False


class AnomalyClassifier(ABC):
    backend_name: str

    @abstractmethod
    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int,
        batch_size: int,
    ) -> dict[str, list[float]]:
        pass

    @abstractmethod
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        pass

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(np.int64)

    @abstractmethod
    def save(self, output_dir: Path) -> Path:
        pass


class TensorFlowCNNClassifier(AnomalyClassifier):
    backend_name = "tensorflow"

    def __init__(self, cfg: PipelineConfig) -> None:
        if not TF_AVAILABLE:
            msg = "TensorFlow is not available in this environment."
            raise RuntimeError(msg)
        self.cfg = cfg
        tf.keras.utils.set_random_seed(cfg.random_seed)
        self.model = self._build_model()

    def _build_model(self):  # type: ignore[no-untyped-def]
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(self.cfg.time_steps, self.cfg.num_features)),
                tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Conv1D(128, kernel_size=3, padding="same", activation="relu"),
                tf.keras.layers.GlobalAveragePooling1D(),
                tf.keras.layers.Dense(64, activation="relu"),
                tf.keras.layers.Dropout(0.25),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.cfg.learning_rate),
            loss="binary_crossentropy",
            metrics=[
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )
        return model

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int,
        batch_size: int,
    ) -> dict[str, list[float]]:
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            )
        ]
        history = self.model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0,
        )
        return {key: [float(v) for v in values] for key, values in history.history.items()}

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probabilities = self.model.predict(x, verbose=0).reshape(-1)
        return probabilities.astype(np.float32)

    def save(self, output_dir: Path) -> Path:
        model_path = output_dir / "tensorflow_model.keras"
        self.model.save(model_path, include_optimizer=False)
        return model_path

    @classmethod
    def load(cls, cfg: PipelineConfig, model_path: Path) -> "TensorFlowCNNClassifier":
        if not TF_AVAILABLE:
            msg = "TensorFlow is required to load tensorflow model artifacts."
            raise RuntimeError(msg)
        instance = cls.__new__(cls)
        instance.cfg = cfg
        instance.model = tf.keras.models.load_model(model_path)
        return instance


class SklearnFallbackClassifier(AnomalyClassifier):
    backend_name = "sklearn"

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.model = RandomForestClassifier(
            n_estimators=220,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=cfg.random_seed,
        )

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int,
        batch_size: int,
    ) -> dict[str, list[float]]:
        del x_val, y_val, epochs, batch_size
        self.model.fit(flatten_sequences(x_train), y_train)
        return {}

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probabilities = self.model.predict_proba(flatten_sequences(x))[:, 1]
        return probabilities.astype(np.float32)

    def save(self, output_dir: Path) -> Path:
        model_path = output_dir / "sklearn_model.joblib"
        joblib.dump(self.model, model_path)
        return model_path

    @classmethod
    def load(cls, cfg: PipelineConfig, model_path: Path) -> "SklearnFallbackClassifier":
        instance = cls.__new__(cls)
        instance.cfg = cfg
        instance.model = joblib.load(model_path)
        return instance


def build_classifier(cfg: PipelineConfig, backend: str = "auto") -> AnomalyClassifier:
    backend_normalized = backend.lower()
    if backend_normalized == "auto":
        return TensorFlowCNNClassifier(cfg) if TF_AVAILABLE else SklearnFallbackClassifier(cfg)
    if backend_normalized == "tensorflow":
        if not TF_AVAILABLE:
            msg = "TensorFlow backend requested but TensorFlow is not installed."
            raise RuntimeError(msg)
        return TensorFlowCNNClassifier(cfg)
    if backend_normalized == "sklearn":
        return SklearnFallbackClassifier(cfg)
    msg = "backend must be one of: auto, tensorflow, sklearn"
    raise ValueError(msg)


def load_classifier(cfg: PipelineConfig, backend: str, model_path: Path) -> AnomalyClassifier:
    backend_normalized = backend.lower()
    if backend_normalized == "tensorflow":
        return TensorFlowCNNClassifier.load(cfg, model_path)
    if backend_normalized == "sklearn":
        return SklearnFallbackClassifier.load(cfg, model_path)
    msg = f"Unknown backend in artifacts: {backend}"
    raise ValueError(msg)
