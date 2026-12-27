"""Scores of a beat classifier, by class, with intervals over patients."""

from typing import Any

import numpy as np

from beataudit.data.labels import CLASSES, V
from beataudit.evals.bootstrap import patient_interval


def decide(probability: np.ndarray, threshold: float) -> np.ndarray:
    """Call V when its probability reaches the threshold, otherwise the likeliest other class."""
    others = probability.copy()
    others[:, V] = -1
    return np.where(probability[:, V] >= threshold, V, others.argmax(axis=1)).astype(np.int8)


def best_threshold(probability: np.ndarray, label: np.ndarray, patient: np.ndarray) -> float:
    """V threshold with the best F1 when every patient counts equally."""
    _, who, sizes = np.unique(patient, return_inverse=True, return_counts=True)
    weight, truth = 1.0 / sizes[who], label == V
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = []
    for threshold in grid:
        called = probability[:, V] >= threshold
        hit = weight[called & truth].sum()
        scores.append(2 * hit / max(weight[called].sum() + weight[truth].sum(), 1e-12))
    return float(grid[int(np.argmax(scores))])


def confusions(called: np.ndarray, label: np.ndarray, patient: np.ndarray) -> np.ndarray:
    """One confusion matrix per patient: rows are the truth, columns the call."""
    names, who = np.unique(patient, return_inverse=True)
    size = len(CLASSES)
    flat = np.bincount(
        who * size * size + label.astype(int) * size + called, minlength=len(names) * size * size
    )
    return flat.reshape(len(names), size, size)


def rates(matrix: np.ndarray) -> dict[str, np.ndarray]:
    """Recall, precision and F1 per class. Works on a stack of matrices."""
    hit = np.diagonal(matrix, axis1=-2, axis2=-1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "recall": hit / matrix.sum(axis=-1),
            "precision": hit / matrix.sum(axis=-2),
            "f1": 2 * hit / (matrix.sum(axis=-1) + matrix.sum(axis=-2)),
        }


def report(called: np.ndarray, label: np.ndarray, patient: np.ndarray) -> dict[str, Any]:
    """Pooled per-class table with intervals from redrawing patients.

    The pooled rates are how papers report this benchmark. For V the average over patients who
    have at least one V beat is given as well.
    """
    matrices = confusions(called, label, patient)
    total = matrices.sum(axis=0)
    pooled = rates(total)
    table: dict[str, Any] = {}
    for column, name in enumerate(CLASSES):
        table[name] = {"beats": int(total[column].sum())}
        for measure, values in pooled.items():
            interval = patient_interval(
                matrices,
                lambda stack, m=measure, c=column: rates(stack.sum(axis=1))[m][:, c],  # type: ignore[misc]
                draws=1000,
            )
            table[name][measure] = float(values[column])
            table[name][f"{measure}_interval"] = interval
    each = rates(matrices)
    have = matrices[:, V].sum(axis=1) > 0
    return {
        "patients": len(matrices),
        "classes": table,
        "confusion": total.tolist(),
        "v_recall_patient_mean": float(np.nanmean(each["recall"][have, V])),
        "v_precision_patient_mean": float(np.nanmean(each["precision"][:, V])),
    }
