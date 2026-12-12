"""Evaluation metrics for imbalanced classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def evaluate(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """All evaluation metrics at a given decision threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    scores = {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }
    return {k: round(float(v), 4) for k, v in scores.items()}


def best_threshold(y_true, y_prob) -> tuple[float, float]:
    """The decision threshold that maximises F1."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    f1s = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in THRESHOLD_GRID]
    i = int(np.argmax(f1s))
    return float(THRESHOLD_GRID[i]), float(f1s[i])


def confusion_frame(y_true, y_prob, threshold: float) -> pd.DataFrame:
    """Confusion matrix as a labelled table."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        cm,
        index=["actual: unsuccessful", "actual: successful"],
        columns=["predicted: unsuccessful", "predicted: successful"],
    )


def majority_baseline(y_true) -> dict[str, float]:
    """What always predicting the majority class scores."""
    y_true = np.asarray(y_true)
    y_pred = np.zeros_like(y_true)
    return {
        "f1": 0.0,
        "mcc": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "roc_auc": 0.5,
    }


def bootstrap_ci(y_true, y_prob, threshold: float, n: int = 2000, seed: int = 0) -> dict:
    """95% bootstrap intervals for ROC-AUC, F1 and MCC."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    draws = {"roc_auc": [], "f1": [], "mcc": []}
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if y_true[i].min() == y_true[i].max():
            continue
        pred = (y_prob[i] >= threshold).astype(int)
        draws["roc_auc"].append(roc_auc_score(y_true[i], y_prob[i]))
        draws["f1"].append(f1_score(y_true[i], pred, zero_division=0))
        draws["mcc"].append(matthews_corrcoef(y_true[i], pred))
    out = {k: [round(float(v), 4) for v in np.percentile(d, [2.5, 97.5])] for k, d in draws.items()}
    out["p_roc_auc_at_or_below_chance"] = round(float(np.mean(np.array(draws["roc_auc"]) <= 0.5)), 4)
    out["resamples"] = len(draws["roc_auc"])
    return out
