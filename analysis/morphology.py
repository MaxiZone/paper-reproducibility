"""Per-image geometric metrics in physical units (thickness, boundary, area errors)."""

from __future__ import annotations
import math
import numpy as np
from analysis import geometry as base

LEVELS = (0.9, 0.95, 0.99)


def physical_row(image_id, split, model, gt, pred, scale):
    raw = base.metric_row(image_id, split, model, model, gt, pred)
    row = {}
    for key, value in raw.items():
        if key in ("gt_area_px", "pred_area_px"):
            row[key.replace("_px", "_um2")] = value * scale**2
        elif key.endswith("_px"):
            row[key[:-3] + "_um"] = value * scale
        else:
            row[key] = value
    g, p = (base.profile(gt), base.profile(pred))
    union = g["active"] | p["active"]
    common = g["active"] & p["active"]
    err = (p["thickness"] - g["thickness"]) * scale
    row.update(
        thickness_mae_union_um=base.safe_mean(abs(err[union])),
        thickness_rmse_union_um=float(np.sqrt(np.mean(err[union] ** 2))) if union.any() else np.nan,
        thickness_bias_union_um=base.safe_mean(err[union]),
        thickness_max_error_um=float(abs(err).max()),
        missed_gt_width_um=float((g["active"] & ~p["active"]).sum() * scale),
        spurious_pred_width_um=float((p["active"] & ~g["active"]).sum() * scale),
        n_common_columns=int(common.sum()),
        n_union_columns=int(union.sum()),
        gt_vertical_hole_area_um2=float((g["thickness"].sum() - gt.sum()) * scale**2),
        pred_vertical_hole_area_um2=float((p["thickness"].sum() - pred.sum()) * scale**2),
    )
    for level in LEVELS:
        row[f"thickness_abs_error_p{int(level * 100)}_union_um"] = empirical(abs(err[union]), level)
    row["area_bias_um2"] = row["pred_area_um2"] - row["gt_area_um2"]
    row["area_abs_error_um2"] = abs(row["area_bias_um2"])
    return (row, g, p)


def empirical(values, coverage):
    values = np.sort(np.asarray(values)[np.isfinite(values)])
    return float(values[math.ceil(coverage * len(values)) - 1]) if len(values) else np.nan
