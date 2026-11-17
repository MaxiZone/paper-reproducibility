from __future__ import annotations

import numpy as np

DEFAULT_THRESHOLD_GRID = tuple(index / 100 for index in range(101))


def binary_confusion_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | int]:
    def ratio(numerator: float, denominator: float) -> float:
        return float(numerator / denominator) if denominator else 0.0

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f2": ratio(5 * tp, 5 * tp + 4 * fn + fp),
        "iou": ratio(tp, tp + fp + fn),
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "fnr": ratio(fn, tp + fn),
        "fpr": ratio(fp, fp + tn),
    }


class BinaryThresholdSweep:
    """Exact counts on a threshold grid using O(pixels + thresholds) memory.

    Decisions use probability > threshold, matching the existing predictors.
    F2 and confusion counts are global pixel metrics, not defect-level metrics.
    """

    def __init__(self, thresholds=DEFAULT_THRESHOLD_GRID):
        # Match float32 probabilities and scalar comparisons in both predictors.
        # Promoting e.g. a float32 probability 0.2 to float64 before comparing to
        # Python's 0.2 would incorrectly turn some exact ties into positives.
        self.thresholds = np.unique(np.asarray(thresholds, dtype=np.float32))
        if self.thresholds.size == 0 or not np.isfinite(self.thresholds).all():
            raise ValueError("Threshold grid must contain finite values.")
        if (self.thresholds < 0).any() or (self.thresholds > 1).any():
            raise ValueError("Thresholds must be in [0, 1].")
        self.positive = np.zeros(self.thresholds.size + 1, dtype=np.int64)
        self.negative = np.zeros_like(self.positive)

    def update(self, probabilities: np.ndarray, target: np.ndarray) -> None:
        probabilities = np.asarray(probabilities, dtype=np.float32)
        target = np.asarray(target)
        if probabilities.shape != target.shape:
            raise ValueError("Probability and target shapes must match.")
        values = probabilities.reshape(-1)
        positive = target.reshape(-1) > 0.5
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("Probabilities must be finite and in [0, 1].")
        buckets = np.searchsorted(self.thresholds, values, side="left")
        self.positive += np.bincount(buckets[positive], minlength=self.positive.size)
        self.negative += np.bincount(buckets[~positive], minlength=self.negative.size)

    def rows(self) -> list[dict[str, float | int]]:
        tp = np.cumsum(self.positive[::-1])[::-1][1:]
        fp = np.cumsum(self.negative[::-1])[::-1][1:]
        fn = self.positive.sum() - tp
        tn = self.negative.sum() - fp
        return [
            {
                "threshold": float(threshold),
                **binary_confusion_metrics(int(a), int(b), int(c), int(d)),
            }
            for threshold, a, b, c, d in zip(self.thresholds, tp, fp, fn, tn)
        ]

    def best_f2(self) -> dict[str, float | int]:
        # Equal F2: prefer recall, then the highest equivalent threshold.
        return max(self.rows(), key=lambda row: (row["f2"], row["recall"], row["threshold"]))


def binary_dice_iou_np(
    pred01: np.ndarray,
    target01: np.ndarray,
    *,
    eps: float = 1e-7,
) -> tuple[float, float]:
    pred = (np.asarray(pred01) > 0).astype(np.float32)
    target = (np.asarray(target01) > 0).astype(np.float32)

    pred_f = pred.reshape(-1)
    target_f = target.reshape(-1)
    inter = float(np.sum(pred_f * target_f))
    union = float(np.sum(pred_f + target_f - pred_f * target_f))
    dice = (2.0 * inter + eps) / (float(pred_f.sum()) + float(target_f.sum()) + eps)
    iou = (inter + eps) / (union + eps)
    return float(dice), float(iou)
