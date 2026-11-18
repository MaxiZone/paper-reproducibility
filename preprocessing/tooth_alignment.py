"""Lower-edge detection, rotation and fixed-height crop of broach tooth images."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class ToothAlignmentConfig:
    threshold_mode: str = "otsu"
    object_is_bright: bool = True
    percentile: float = 55.0
    blur_ksize: int = 31
    close_kernel: tuple[int, int] = (81, 31)
    open_kernel: tuple[int, int] = (9, 9)

    side_margin_frac: float = 0.08
    mad_scale: float = 3.0
    min_residual_px: float = 4.0
    max_iterations: int = 6
    lower_edge_band_px: float = 24.0
    min_lower_edge_points: int = 50
    min_lower_edge_x_span_frac: float = 0.30

    component_min_area_fraction: float = 0.003
    component_min_area_ratio_to_largest: float = 0.03
    component_center_max_distance: float = 0.65
    component_center_weight: float = 1.25
    component_max_centroid_y: float = 0.72
    component_min_aspect_ratio: float = 1.75
    component_min_width_fraction: float = 0.25
    component_min_fill_ratio: float = 0.35
    component_min_mean_ratio_to_brightest: float = 0.65
    component_brightness_weight: float = 1.50
    component_upper_weight: float = 1.00
    component_horizontal_weight: float = 0.50

    crop_height: int = 128
    bottom_margin_px: int = 20
    image_border_value: tuple[int, int, int] = (0, 0, 0)
    mask_border_value: int = 0


@dataclass(frozen=True)
class ToothAlignmentResult:
    image: np.ndarray
    metadata: dict[str, Any]


def align_and_crop_image(
    image_rgb: np.ndarray,
    config: ToothAlignmentConfig | None = None,
) -> np.ndarray:
    """Rotate and crop an RGB tooth image.

    Parameters
    ----------
    image_rgb:
        RGB uint8 image with shape ``(H, W, 3)``.
    config:
        Optional parameters controlling detection, rotation and crop.

    Returns
    -------
    np.ndarray
        RGB image after ``detect edge -> rotate -> crop``. The returned height is
        ``config.crop_height``.
    """
    return align_and_crop_image_with_metadata(image_rgb, config).image


def align_and_crop_image_with_metadata(
    image_rgb: np.ndarray,
    config: ToothAlignmentConfig | None = None,
) -> ToothAlignmentResult:
    """Rotate and crop an RGB tooth image, returning debug metadata."""
    cfg = config or ToothAlignmentConfig()
    alignment = _compute_alignment(image_rgb, cfg)
    crop, crop_info, _ = _crop_above_rotated_edge(
        alignment["rotated_image"],
        alignment["rotation_matrix"],
        alignment["fit"]["inlier_points"],
        crop_height=cfg.crop_height,
        bottom_margin_px=cfg.bottom_margin_px,
        border_value=cfg.image_border_value,
    )

    metadata = {
        "angle_deg": alignment["fit"]["angle_deg"],
        "rotation_deg": alignment["fit"]["rotation_deg"],
        "inlier_ratio": alignment["fit"]["inlier_ratio"],
        "residual_mad_px": alignment["fit"]["residual_mad_px"],
        "rotation_matrix": alignment["rotation_matrix"],
        "crop_info": crop_info,
        "bbox": alignment["bbox"],
        "component_info": alignment["segmentation"]["component_info"],
    }
    return ToothAlignmentResult(image=crop, metadata=metadata)


def align_and_crop_image_and_mask(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    config: ToothAlignmentConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply the same rotation and crop to an RGB image and its GT mask.

    The image is rotated with linear interpolation. The mask is rotated with
    nearest-neighbor interpolation so label values are preserved.
    """
    cfg = config or ToothAlignmentConfig()
    _validate_mask_compatible(image_rgb, mask)

    alignment = _compute_alignment(image_rgb, cfg)
    rotated_image = alignment["rotated_image"]
    rotation_matrix = alignment["rotation_matrix"]

    cropped_image, crop_info, _ = _crop_above_rotated_edge(
        rotated_image,
        rotation_matrix,
        alignment["fit"]["inlier_points"],
        crop_height=cfg.crop_height,
        bottom_margin_px=cfg.bottom_margin_px,
        border_value=cfg.image_border_value,
    )

    rotated_mask = _warp_mask_with_matrix(
        mask,
        rotation_matrix,
        rotated_image.shape[:2],
        border_value=cfg.mask_border_value,
    )
    cropped_mask = _crop_with_info(rotated_mask, crop_info, border_value=cfg.mask_border_value)

    metadata = {
        "angle_deg": alignment["fit"]["angle_deg"],
        "rotation_deg": alignment["fit"]["rotation_deg"],
        "inlier_ratio": alignment["fit"]["inlier_ratio"],
        "residual_mad_px": alignment["fit"]["residual_mad_px"],
        "rotation_matrix": rotation_matrix,
        "crop_info": crop_info,
        "bbox": alignment["bbox"],
        "component_info": alignment["segmentation"]["component_info"],
    }
    return cropped_image, cropped_mask, metadata


def detect_tooth_edge(
    image_rgb: np.ndarray,
    config: ToothAlignmentConfig | None = None,
) -> dict[str, Any]:
    """Detect the tooth and lower edge without rotating or cropping."""
    cfg = config or ToothAlignmentConfig()
    alignment = _compute_alignment(image_rgb, cfg, rotate=False)
    return {
        "segmentation": alignment["segmentation"],
        "edge_points": alignment["edge_points"],
        "all_edge_points": alignment["all_edge_points"],
        "bbox": alignment["bbox"],
        "fit": alignment["fit"],
    }


def _compute_alignment(
    image_rgb: np.ndarray,
    cfg: ToothAlignmentConfig,
    *,
    rotate: bool = True,
) -> dict[str, Any]:
    image_rgb = _validate_rgb(image_rgb)
    segmentation = _segment_tooth(image_rgb, cfg)
    edge_points, all_edge_points, bbox = _extract_lower_edge(
        segmentation["mask"],
        side_margin_frac=cfg.side_margin_frac,
        lower_band_px=cfg.lower_edge_band_px,
        min_points=cfg.min_lower_edge_points,
        min_x_span_frac=cfg.min_lower_edge_x_span_frac,
    )
    fit = _fit_line_robust(edge_points, cfg)

    result: dict[str, Any] = {
        "segmentation": segmentation,
        "edge_points": edge_points,
        "all_edge_points": all_edge_points,
        "bbox": bbox,
        "fit": fit,
    }

    if rotate:
        rotated_image, rotation_matrix = _rotate_image_bound(
            image_rgb,
            fit["rotation_deg"],
            interpolation=cv2.INTER_LINEAR,
            border_value=cfg.image_border_value,
        )
        result["rotated_image"] = rotated_image
        result["rotation_matrix"] = rotation_matrix

    return result


def _validate_rgb(image_rgb: np.ndarray) -> np.ndarray:
    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"image_rgb must have shape (H, W, 3); got {image_rgb.shape}")
    if image_rgb.dtype != np.uint8:
        raise ValueError(f"image_rgb must have dtype uint8; got {image_rgb.dtype}")
    return np.ascontiguousarray(image_rgb)


def _validate_mask_compatible(image_rgb: np.ndarray, mask: np.ndarray) -> None:
    _validate_rgb(image_rgb)
    mask = np.asarray(mask)
    if mask.ndim not in (2, 3):
        raise ValueError(f"mask must have shape (H, W) or (H, W, C); got {mask.shape}")
    if mask.shape[:2] != image_rgb.shape[:2]:
        raise ValueError(f"mask shape {mask.shape[:2]} does not match image {image_rgb.shape[:2]}")


def _make_odd(value: int) -> int:
    value = int(value)
    return value if value % 2 == 1 else value + 1


def _threshold_tooth(
    gray: np.ndarray, cfg: ToothAlignmentConfig
) -> tuple[np.ndarray, np.ndarray, float]:
    blur_ksize = _make_odd(cfg.blur_ksize)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    if cfg.threshold_mode == "otsu":
        threshold_value, mask = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
    elif cfg.threshold_mode == "percentile":
        threshold_value = float(np.percentile(blurred, cfg.percentile))
        _, mask = cv2.threshold(blurred, threshold_value, 255, cv2.THRESH_BINARY)
    else:
        raise ValueError(f"Unsupported threshold_mode: {cfg.threshold_mode}")

    if not cfg.object_is_bright:
        mask = cv2.bitwise_not(mask)

    return mask.astype(np.uint8), blurred, float(threshold_value)


def _segment_tooth(image_rgb: np.ndarray, cfg: ToothAlignmentConfig) -> dict[str, Any]:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    raw_mask, blurred, threshold_value = _threshold_tooth(gray, cfg)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, cfg.close_kernel)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, cfg.open_kernel)

    clean = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, close_kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, open_kernel)

    component, component_info = _select_tooth_component(clean, gray, cfg)
    filled, contour = _fill_external_contour(component)

    return {
        "gray": gray,
        "blurred": blurred,
        "raw_mask": raw_mask,
        "clean_mask": clean,
        "component_mask": component,
        "component_info": component_info,
        "mask": filled,
        "contour": contour,
        "threshold_value": threshold_value,
    }


def _select_tooth_component(
    mask: np.ndarray,
    gray: np.ndarray,
    cfg: ToothAlignmentConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        raise ValueError("No tooth component found")

    h, w = mask.shape[:2]
    image_area = float(h * w)
    image_center = np.asarray([w / 2.0, h / 2.0], dtype=float)
    half_diagonal = max(1.0, float(np.hypot(w, h) / 2.0))
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    max_area = float(areas.max())
    min_area = max(
        cfg.component_min_area_fraction * image_area,
        cfg.component_min_area_ratio_to_largest * max_area,
    )

    mean_by_label = {
        label: float(gray[labels == label].mean())
        for label in range(1, num_labels)
        if float(stats[label, cv2.CC_STAT_AREA]) >= min_area
    }
    if not mean_by_label:
        mean_by_label = {
            label: float(gray[labels == label].mean())
            for label in range(1, num_labels)
        }
    brightest_mean = max(mean_by_label.values())

    candidates = []
    for label in range(1, num_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        component_w = int(stats[label, cv2.CC_STAT_WIDTH])
        component_h = int(stats[label, cv2.CC_STAT_HEIGHT])
        aspect_ratio = component_w / max(1, component_h)
        width_fraction = component_w / max(1, w)
        fill_ratio = area / max(1.0, float(component_w * component_h))
        mean_intensity = mean_by_label.get(label, float(gray[labels == label].mean()))
        brightness_score = mean_intensity / max(1.0, brightest_mean)

        centroid = centroids[label].astype(float)
        centroid_x_norm = float(centroid[0] / max(1, w))
        centroid_y_norm = float(centroid[1] / max(1, h))
        center_distance = float(np.linalg.norm(centroid - image_center) / half_diagonal)
        center_score = 1.0 - min(center_distance, 1.0)
        area_score = area / max_area
        upper_score = 1.0 - min(centroid_y_norm, 1.0)
        horizontal_score = min(aspect_ratio / 5.0, 1.0)
        score = (
            area_score
            + cfg.component_center_weight * center_score
            + cfg.component_brightness_weight * brightness_score
            + cfg.component_upper_weight * upper_score
            + cfg.component_horizontal_weight * horizontal_score
        )
        passes_geometry = (
            centroid_y_norm <= cfg.component_max_centroid_y
            and aspect_ratio >= cfg.component_min_aspect_ratio
            and width_fraction >= cfg.component_min_width_fraction
            and fill_ratio >= cfg.component_min_fill_ratio
            and brightness_score >= cfg.component_min_mean_ratio_to_brightest
        )

        candidates.append(
            {
                "label": label,
                "area": area,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": component_w,
                "bbox_h": component_h,
                "centroid_x": float(centroid[0]),
                "centroid_y": float(centroid[1]),
                "centroid_x_norm": centroid_x_norm,
                "centroid_y_norm": centroid_y_norm,
                "center_distance": center_distance,
                "aspect_ratio": float(aspect_ratio),
                "width_fraction": float(width_fraction),
                "fill_ratio": float(fill_ratio),
                "mean_intensity": mean_intensity,
                "brightness_score": float(brightness_score),
                "area_score": area_score,
                "center_score": center_score,
                "upper_score": upper_score,
                "horizontal_score": horizontal_score,
                "passes_geometry": passes_geometry,
                "score": float(score),
            }
        )

    if not candidates:
        largest_label = 1 + int(np.argmax(areas))
        selected = _component_info_for_label(
            largest_label,
            labels,
            stats,
            centroids,
            gray,
            w,
            h,
            score=np.nan,
        )
    else:
        geometry_candidates = [c for c in candidates if c["passes_geometry"]]
        central_candidates = [
            candidate
            for candidate in geometry_candidates
            if candidate["center_distance"] <= cfg.component_center_max_distance
        ]
        if central_candidates:
            selected = max(central_candidates, key=lambda candidate: candidate["score"])
        elif geometry_candidates:
            selected = max(geometry_candidates, key=lambda candidate: candidate["score"])
        else:
            selected = max(candidates, key=lambda candidate: candidate["score"])

    component = ((labels == selected["label"]).astype(np.uint8) * 255)
    selected["n_candidates"] = len(candidates)
    return component, selected


def _component_info_for_label(
    label: int,
    labels: np.ndarray,
    stats: np.ndarray,
    centroids: np.ndarray,
    gray: np.ndarray,
    w: int,
    h: int,
    *,
    score: float,
) -> dict[str, Any]:
    component_w = int(stats[label, cv2.CC_STAT_WIDTH])
    component_h = int(stats[label, cv2.CC_STAT_HEIGHT])
    area = float(stats[label, cv2.CC_STAT_AREA])
    aspect_ratio = component_w / max(1, component_h)
    fill_ratio = area / max(1.0, float(component_w * component_h))
    centroid = centroids[label]
    return {
        "label": int(label),
        "area": area,
        "bbox_x": int(stats[label, cv2.CC_STAT_LEFT]),
        "bbox_y": int(stats[label, cv2.CC_STAT_TOP]),
        "bbox_w": component_w,
        "bbox_h": component_h,
        "centroid_x": float(centroid[0]),
        "centroid_y": float(centroid[1]),
        "centroid_x_norm": float(centroid[0] / max(1, w)),
        "centroid_y_norm": float(centroid[1] / max(1, h)),
        "center_distance": np.nan,
        "aspect_ratio": float(aspect_ratio),
        "width_fraction": float(component_w / max(1, w)),
        "fill_ratio": float(fill_ratio),
        "mean_intensity": float(gray[labels == label].mean()),
        "brightness_score": np.nan,
        "area_score": 1.0,
        "center_score": np.nan,
        "upper_score": np.nan,
        "horizontal_score": np.nan,
        "passes_geometry": False,
        "score": score,
    }


def _fill_external_contour(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No external contour found")

    contour = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    return filled, contour


def _extract_lower_edge(
    mask: np.ndarray,
    *,
    side_margin_frac: float,
    lower_band_px: float | None,
    min_points: int,
    min_x_span_frac: float,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        raise ValueError("Empty tooth mask")

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bbox = (x_min, y_min, x_max, y_max)

    edge_points = []
    for x in range(x_min, x_max + 1):
        column_y = np.flatnonzero(mask[:, x] > 0)
        if column_y.size:
            edge_points.append((x, int(column_y[-1])))

    all_points = np.asarray(edge_points, dtype=float)
    width = max(1, x_max - x_min)
    keep_side = (
        (all_points[:, 0] >= x_min + side_margin_frac * width)
        & (all_points[:, 0] <= x_max - side_margin_frac * width)
    )
    side_points = all_points[keep_side]
    if len(side_points) < 2:
        raise ValueError("Not enough points after applying the side margin")

    if lower_band_px is None:
        return side_points, all_points, bbox

    y_reference = float(side_points[:, 1].max())
    y_range = float(side_points[:, 1].max() - side_points[:, 1].min())
    required_x_span = min_x_span_frac * width
    band_px = float(lower_band_px)

    while True:
        keep_band = side_points[:, 1] >= y_reference - band_px
        selected_points = side_points[keep_band]
        x_span = float(np.ptp(selected_points[:, 0])) if len(selected_points) else 0.0

        enough_points = len(selected_points) >= min_points
        enough_span = x_span >= required_x_span
        cannot_expand = band_px >= y_range
        if (enough_points and enough_span) or cannot_expand:
            break

        band_px = min(y_range, band_px * 1.5)

    if len(selected_points) < 2:
        raise ValueError("Not enough lower-edge points")

    return selected_points, all_points, bbox


def _fit_line_robust(points: np.ndarray, cfg: ToothAlignmentConfig) -> dict[str, Any]:
    if len(points) < 2:
        raise ValueError("At least 2 points are required to fit a line")

    x = points[:, 0].astype(float)
    y = points[:, 1].astype(float)
    inliers = np.ones(len(points), dtype=bool)
    threshold = np.inf

    for _ in range(cfg.max_iterations):
        if inliers.sum() < 2:
            raise ValueError("Too many outliers to fit the line")

        slope, intercept = np.polyfit(x[inliers], y[inliers], 1)
        residuals = y - (slope * x + intercept)
        centered = residuals[inliers] - np.median(residuals[inliers])
        sigma = 1.4826 * np.median(np.abs(centered))
        threshold = max(cfg.min_residual_px, cfg.mad_scale * sigma)
        next_inliers = np.abs(residuals) <= threshold

        if np.array_equal(next_inliers, inliers):
            break
        inliers = next_inliers

    slope, intercept = np.polyfit(x[inliers], y[inliers], 1)
    residuals = y - (slope * x + intercept)
    residual_mad = 1.4826 * np.median(
        np.abs(residuals[inliers] - np.median(residuals[inliers]))
    )
    angle_deg = float(np.degrees(np.arctan(slope)))

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "angle_deg": angle_deg,
        "rotation_deg": angle_deg,
        "inliers": inliers,
        "inlier_ratio": float(inliers.mean()),
        "residual_mad_px": float(residual_mad),
        "threshold_px": float(threshold),
        "inlier_points": points[inliers],
        "outlier_points": points[~inliers],
    }


def _rotate_image_bound(
    image: np.ndarray,
    angle_deg: float,
    *,
    interpolation: int,
    border_value: int | tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=interpolation,
        borderValue=border_value,
    )
    return rotated, matrix


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        raise ValueError("No points to transform")
    homogeneous = np.column_stack([points[:, 0], points[:, 1], np.ones(len(points))])
    return homogeneous @ matrix.T


def _crop_above_rotated_edge(
    rotated_image: np.ndarray,
    rotation_matrix: np.ndarray,
    edge_points: np.ndarray,
    *,
    crop_height: int,
    bottom_margin_px: int,
    border_value: int | tuple[int, ...],
) -> tuple[np.ndarray, dict[str, int | float], np.ndarray]:
    rotated_edge_points = _transform_points(edge_points, rotation_matrix)
    edge_y = float(np.median(rotated_edge_points[:, 1]))

    bottom_exclusive = int(round(edge_y)) + 1 + int(bottom_margin_px)
    top = bottom_exclusive - int(crop_height)

    h = rotated_image.shape[0]
    pad_top = max(0, -top)
    pad_bottom = max(0, bottom_exclusive - h)

    if pad_top or pad_bottom:
        padded = cv2.copyMakeBorder(
            rotated_image,
            pad_top,
            pad_bottom,
            0,
            0,
            borderType=cv2.BORDER_CONSTANT,
            value=border_value,
        )
        top += pad_top
        bottom_exclusive += pad_top
    else:
        padded = rotated_image

    crop = padded[top:bottom_exclusive, :]
    if crop.shape[0] != crop_height:
        raise ValueError(f"Unexpected crop height: {crop.shape[0]} != {crop_height}")

    crop_info = {
        "edge_y": edge_y,
        "top": int(top),
        "bottom_exclusive": int(bottom_exclusive),
        "pad_top": int(pad_top),
        "pad_bottom": int(pad_bottom),
        "crop_height": int(crop_height),
        "bottom_margin_px": int(bottom_margin_px),
    }
    return crop, crop_info, rotated_edge_points


def _crop_with_info(
    image: np.ndarray,
    crop_info: dict[str, int | float],
    *,
    border_value: int | tuple[int, ...],
) -> np.ndarray:
    pad_top = int(crop_info["pad_top"])
    pad_bottom = int(crop_info["pad_bottom"])
    top = int(crop_info["top"])
    bottom_exclusive = int(crop_info["bottom_exclusive"])
    crop_height = int(crop_info["crop_height"])

    if pad_top or pad_bottom:
        padded = cv2.copyMakeBorder(
            image,
            pad_top,
            pad_bottom,
            0,
            0,
            borderType=cv2.BORDER_CONSTANT,
            value=border_value,
        )
    else:
        padded = image

    crop = padded[top:bottom_exclusive, :]
    if crop.shape[0] != crop_height:
        raise ValueError(f"Unexpected crop height: {crop.shape[0]} != {crop_height}")
    return crop


def _warp_mask_with_matrix(
    mask: np.ndarray,
    matrix: np.ndarray,
    output_shape: tuple[int, int],
    *,
    border_value: int,
) -> np.ndarray:
    height, width = output_shape
    if mask.ndim == 3:
        border_value_cv: int | tuple[int, ...] = tuple([border_value] * mask.shape[2])
    else:
        border_value_cv = border_value

    return cv2.warpAffine(
        mask,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderValue=border_value_cv,
    )
