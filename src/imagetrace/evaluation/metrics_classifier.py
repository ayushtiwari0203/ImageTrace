"""Evaluation metrics and conservative confidence thresholding for manipulation classification."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_prob_manipulated: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and confusion matrix."""
    true_arr = np.asarray(y_true, dtype=np.int64)
    prob_arr = np.asarray(y_prob_manipulated, dtype=np.float64)
    pred_arr = (prob_arr >= threshold).astype(np.int64)

    cm = confusion_matrix(true_arr, pred_arr, labels=[0, 1])
    try:
        auc = float(roc_auc_score(true_arr, prob_arr)) if len(np.unique(true_arr)) > 1 else None
    except ValueError:
        auc = None

    return {
        "num_samples": int(len(true_arr)),
        "accuracy": round(float(accuracy_score(true_arr, pred_arr)), 4),
        "precision": round(float(precision_score(true_arr, pred_arr, zero_division=0)), 4),
        "recall": round(float(recall_score(true_arr, pred_arr, zero_division=0)), 4),
        "f1": round(float(f1_score(true_arr, pred_arr, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "labels": ["authentic", "manipulated"],
    }


def interpret_manipulation_probability(
    prob_manipulated: float,
    inconclusive_low: float = 0.35,
    inconclusive_high: float = 0.65,
) -> tuple[str, float]:
    """Map probability to authentic / manipulated / inconclusive conservatively."""
    prob_manip = float(np.clip(prob_manipulated, 0.0, 1.0))
    prob_auth = 1.0 - prob_manip
    confidence = max(prob_manip, prob_auth)
    if inconclusive_low <= prob_manip <= inconclusive_high:
        return "inconclusive", confidence
    if prob_manip > inconclusive_high:
        return "manipulated", prob_manip
    return "authentic", prob_auth
