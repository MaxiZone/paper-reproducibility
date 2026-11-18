"""Per-image segmentation, geometric and contour metrics, and their per-run aggregation."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from analysis.morphology import physical_row
from training.common.metrics import binary_confusion_metrics


def finite_mean(v):
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def morphology(identity, model, gt, pred, scale, boundaries=False):
    row, _, _ = physical_row(identity, "validation_T1", model, gt, pred, scale)
    tp, fp, fn, tn = [int(a.sum()) for a in (gt & pred, ~gt & pred, gt & ~pred, ~gt & ~pred)]
    row.update(binary_confusion_metrics(tp, fp, fn, tn))
    if not gt.any():
        row.update(recall=np.nan, fnr=np.nan)
    if not pred.any():
        row["precision"] = np.nan
    if not (gt | pred).any():
        row.update(iou=1.0, dice=1.0, f2=np.nan)
    row.update(image_id=identity, fp_area_um2=fp * scale**2, fn_area_um2=fn * scale**2)
    if boundaries:
        if gt.any() and pred.any():
            g = gt & ~binary_erosion(gt, structure=np.ones((3, 3)), border_value=0)
            p = pred & ~binary_erosion(pred, structure=np.ones((3, 3)), border_value=0)
            dist = np.r_[distance_transform_edt(~g)[p], distance_transform_edt(~p)[g]] * scale
            row.update(
                boundary_assd_um=float(dist.mean()), boundary_hd95_um=float(np.quantile(dist, 0.95))
            )
        else:
            row.update(boundary_assd_um=np.nan, boundary_hd95_um=np.nan)
    return row


def aggregate(rows, threshold):
    counts = {k: sum((r[k] for r in rows)) for k in ("tp", "fp", "fn", "tn")}
    result = dict(threshold=float(threshold), **binary_confusion_metrics(**counts))
    if counts["tp"] + counts["fp"] == 0:
        result["precision"] = np.nan
    pos = [r for r in rows if not r["gt_empty"]]
    empty = [r for r in rows if r["gt_empty"]]
    result.update(
        n_images=len(rows),
        n_positive=len(pos),
        n_empty=len(empty),
        macro_iou=finite_mean([r["iou"] for r in rows]),
        empty_with_fp=sum((r["fp"] > 0 for r in empty)),
        empty_fp_pixels=sum((r["fp"] for r in empty)),
        empty_fp_area_um2_mean=finite_mean([r["fp_area_um2"] for r in empty]),
        positive_pred_empty=sum((r["tp"] + r["fp"] == 0 for r in pos)),
    )
    metrics = [
        "thickness_mae_union_um",
        "thickness_bias_union_um",
        "thickness_max_error_um",
        "thickness_abs_error_p95_union_um",
        "lower_edge_mae_common_um",
        "upper_edge_mae_common_um",
        "max_thickness_abs_error_um",
        "width_columns_abs_error_um",
        "area_bias_um2",
        "area_abs_error_um2",
        "missed_gt_width_um",
        "spurious_pred_width_um",
        "boundary_assd_um",
        "boundary_hd95_um",
    ]
    for key in metrics:
        vals = np.array([r.get(key, np.nan) for r in pos], dtype=float)
        vals = vals[np.isfinite(vals)]
        result[key + "_mean_positive"] = float(vals.mean()) if len(vals) else np.nan
        result[key + "_n_positive"] = len(vals)
    vals = [r["thickness_mae_union_um"] for r in pos]
    result["thickness_mae_union_um_p95_images_positive"] = (
        float(np.quantile(vals, 0.95)) if vals else np.nan
    )
    result["thickness_mae_union_um_mean_all"] = finite_mean(
        [r["thickness_mae_union_um"] for r in rows]
    )
    return result
