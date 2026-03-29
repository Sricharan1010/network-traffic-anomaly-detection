from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def flatten_sequences(x: np.ndarray) -> np.ndarray:
    return x.reshape(x.shape[0], -1)


def fit_sequence_scaler(x_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(flatten_sequences(x_train))
    return scaler


def transform_sequences(x: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    flattened = flatten_sequences(x)
    transformed = scaler.transform(flattened)
    return transformed.reshape(x.shape).astype(np.float32)

