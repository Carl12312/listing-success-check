"""Probability calibration."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def fit_platt(raw_prob, y) -> dict[str, float]:
    """Fit calibrated_logodds = a * raw_logodds + b on out-of-fold predictions."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(logit(raw_prob).reshape(-1, 1), np.asarray(y, dtype=int))
    return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}


def calibrate(raw_prob, cal: dict[str, float]) -> np.ndarray:
    return sigmoid(cal["a"] * logit(raw_prob) + cal["b"])


def brier(y, p) -> float:
    y = np.asarray(y, dtype=float)
    return float(np.mean((np.asarray(p, dtype=float) - y) ** 2))
