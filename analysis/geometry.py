"""Column-wise mask profiles: vertical thickness and upper/lower boundaries (pixels)."""

from __future__ import annotations
import numpy as np

# 6.21567 um per pixel, scale provided by CFAA (Section 'Dataset and Image Acquisition').
UM_PER_PX_REFERENCE = 1000.0 / 160.8837


def profile(mask: np.ndarray) -> dict[str, np.ndarray]:
    h, _ = mask.shape
    active = mask.any(axis=0)
    first = np.argmax(mask, axis=0).astype(float)
    last = (h - 1 - np.argmax(mask[::-1], axis=0)).astype(float)
    upper = np.where(active, first, np.nan)
    lower = np.where(active, last, np.nan)
    thickness = np.where(active, lower - upper + 1.0, 0.0)
    return {"active": active, "upper": upper, "lower": lower, "thickness": thickness}


def safe_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else np.nan


def safe_quantile(values: np.ndarray, q: float) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if values.size else np.nan


def span(active: np.ndarray) -> int:
    xs = np.flatnonzero(active)
    return int(xs[-1] - xs[0] + 1) if xs.size else 0


def metric_row(
    image_id: str, split: str, model: str, display: str, gt: np.ndarray, pred: np.ndarray
) -> dict[str, float | int | str | bool]:
    gt_p = profile(gt)
    pred_p = profile(pred)
    gt_active = gt_p["active"]
    pred_active = pred_p["active"]
    common = gt_active & pred_active
    union = gt_active | pred_active
    gt_width = int(gt_active.sum())
    pred_width = int(pred_active.sum())
    overlap_width = int(common.sum())
    union_width = int(union.sum())
    thickness_error = pred_p["thickness"] - gt_p["thickness"]
    upper_error = pred_p["upper"][common] - gt_p["upper"][common]
    lower_error = pred_p["lower"][common] - gt_p["lower"][common]
    gt_area = int(gt.sum())
    pred_area = int(pred.sum())
    image_area = int(gt.size)
    return {
        "image_id": image_id,
        "split": split,
        "model": model,
        "display": display,
        "height_px": gt.shape[0],
        "image_width_px": gt.shape[1],
        "gt_empty": gt_area == 0,
        "pred_empty": pred_area == 0,
        "gt_area_px": gt_area,
        "pred_area_px": pred_area,
        "area_bias_pp": 100.0 * (pred_area - gt_area) / image_area,
        "area_abs_error_pp": 100.0 * abs(pred_area - gt_area) / image_area,
        "gt_width_columns_px": gt_width,
        "pred_width_columns_px": pred_width,
        "width_columns_bias_px": pred_width - gt_width,
        "width_columns_abs_error_px": abs(pred_width - gt_width),
        "gt_span_px": span(gt_active),
        "pred_span_px": span(pred_active),
        "span_bias_px": span(pred_active) - span(gt_active),
        "span_abs_error_px": abs(span(pred_active) - span(gt_active)),
        "column_support_iou": overlap_width / union_width if union_width else 1.0,
        "column_recall": overlap_width / gt_width if gt_width else np.nan,
        "column_precision": overlap_width / pred_width if pred_width else np.nan,
        "missed_gt_columns_rate": 1.0 - overlap_width / gt_width if gt_width else np.nan,
        "spurious_pred_columns_rate": 1.0 - overlap_width / pred_width if pred_width else np.nan,
        "thickness_mae_all_x_px": safe_mean(np.abs(thickness_error)),
        "thickness_rmse_all_x_px": float(np.sqrt(np.mean(thickness_error**2))),
        "thickness_bias_all_x_px": safe_mean(thickness_error),
        "thickness_p95_all_x_px": safe_quantile(np.abs(thickness_error), 0.95),
        "thickness_mae_common_px": safe_mean(np.abs(thickness_error[common])),
        "upper_edge_mae_common_px": safe_mean(np.abs(upper_error)),
        "upper_edge_bias_common_px": safe_mean(upper_error),
        "lower_edge_mae_common_px": safe_mean(np.abs(lower_error)),
        "lower_edge_bias_common_px": safe_mean(lower_error),
        "gt_max_thickness_px": float(gt_p["thickness"].max()),
        "pred_max_thickness_px": float(pred_p["thickness"].max()),
        "max_thickness_bias_px": float(pred_p["thickness"].max() - gt_p["thickness"].max()),
        "max_thickness_abs_error_px": float(
            abs(pred_p["thickness"].max() - gt_p["thickness"].max())
        ),
    }
