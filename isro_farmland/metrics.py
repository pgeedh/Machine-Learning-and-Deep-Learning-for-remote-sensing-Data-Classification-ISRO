"""Scores computed from a confusion matrix (rows: truth, columns: prediction)."""

from __future__ import annotations

import numpy as np

from .config import CLASS_NAMES, IGNORE


def confusion(truth: np.ndarray, predicted: np.ndarray, classes: int = len(CLASS_NAMES)) -> np.ndarray:
    keep = truth != IGNORE
    pairs = classes * truth[keep].astype(np.int64) + predicted[keep]
    return np.bincount(pairs, minlength=classes * classes).reshape(classes, classes)


def scores(matrix: np.ndarray) -> dict:
    """Overall accuracy plus per-class precision, recall and IoU.

    IoU = correct / (correct + false alarms + misses). Unlike accuracy it cannot
    look good just because one class covers most of the map. A class with no
    true pixels scores None and is left out of the mean.
    """
    correct = np.diag(matrix).astype(float)
    truth = matrix.sum(axis=1).astype(float)
    predicted = matrix.sum(axis=0).astype(float)

    per_class = {}
    for i, name in enumerate(CLASS_NAMES[: len(matrix)]):
        present = truth[i] > 0
        per_class[name] = {
            "precision": float(correct[i] / max(predicted[i], 1)) if present else None,
            "recall": float(correct[i] / truth[i]) if present else None,
            "iou": float(correct[i] / (truth[i] + predicted[i] - correct[i])) if present else None,
            "pixels": int(truth[i]),
        }

    ious = [c["iou"] for c in per_class.values() if c["iou"] is not None]
    return {
        "accuracy": float(correct.sum() / max(matrix.sum(), 1)),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "classes": per_class,
    }


def format_scores(title: str, result: dict) -> str:
    lines = [f"{title}: accuracy {result['accuracy']:.3f}, mean IoU {result['mean_iou']:.3f}",
             f"  {'class':<10}{'precision':>10}{'recall':>9}{'IoU':>7}{'pixels':>11}"]
    for name, c in result["classes"].items():
        if c["iou"] is None:
            lines.append(f"  {name:<10}{'-':>10}{'-':>9}{'-':>7}{0:>11}")
        else:
            lines.append(f"  {name:<10}{c['precision']:>10.3f}{c['recall']:>9.3f}{c['iou']:>7.3f}{c['pixels']:>11}")
    return "\n".join(lines)
