from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .data import (
    ImageMaskPair,
    load_binary_mask01,
    load_gray_float01,
    normalize_extensions,
    pair_image_mask_paths,
)
from .metrics import (
    BinaryThresholdSweep,
    DEFAULT_THRESHOLD_GRID,
    binary_confusion_metrics,
    binary_dice_iou_np,
)

FEATURE_NAMES = (
    "intensity",
    "mean_3",
    "mean_9",
    "std_9",
    "sobel_x",
    "sobel_y",
    "grad_mag",
    "laplacian",
    "x_norm",
    "y_norm",
)


def compute_feature_maps(image01: np.ndarray) -> np.ndarray:
    image = np.asarray(image01, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape={image.shape}.")

    mean_3 = cv2.blur(image, ksize=(3, 3))
    mean_9 = cv2.blur(image, ksize=(9, 9))
    sq_mean_9 = cv2.blur(image * image, ksize=(9, 9))
    std_9 = np.sqrt(np.maximum(sq_mean_9 - mean_9 * mean_9, 0.0))

    sobel_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y)
    laplacian = cv2.Laplacian(image, cv2.CV_32F, ksize=3)

    h, w = image.shape
    x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None].repeat(w, axis=1)

    return np.stack(
        [
            image,
            mean_3,
            mean_9,
            std_9,
            sobel_x,
            sobel_y,
            grad_mag,
            laplacian,
            x_norm,
            y_norm,
        ],
        axis=-1,
    ).astype(np.float32, copy=False)


def _sample_indices_for_mask(
    mask01: np.ndarray,
    *,
    pixels_per_image: int,
    positive_fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    flat_mask = mask01.reshape(-1) > 0
    pos_idx = np.flatnonzero(flat_mask)
    neg_idx = np.flatnonzero(~flat_mask)

    n_total = min(int(pixels_per_image), flat_mask.size)
    n_pos_target = int(round(n_total * float(positive_fraction)))
    n_pos = min(n_pos_target, pos_idx.size)
    n_neg = min(n_total - n_pos, neg_idx.size)

    if n_pos < n_pos_target and neg_idx.size > n_neg:
        n_neg = min(n_total - n_pos, neg_idx.size)
    if n_neg < n_total - n_pos and pos_idx.size > n_pos:
        n_pos = min(n_total - n_neg, pos_idx.size)

    sampled_parts = []
    if n_pos > 0:
        sampled_parts.append(rng.choice(pos_idx, size=n_pos, replace=False))
    if n_neg > 0:
        sampled_parts.append(rng.choice(neg_idx, size=n_neg, replace=False))

    if not sampled_parts:
        raise ValueError("Mask has no pixels to sample.")

    sampled = np.concatenate(sampled_parts)
    rng.shuffle(sampled)
    return sampled


def build_training_matrix(
    pairs: Sequence[ImageMaskPair],
    *,
    pixels_per_image: int,
    positive_fraction: float,
    max_train_pixels: int,
    mask_threshold: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    for pair in pairs:
        image = load_gray_float01(pair.image_path)
        mask = load_binary_mask01(pair.mask_path, threshold=mask_threshold)
        feature_maps = compute_feature_maps(image)
        sampled_idx = _sample_indices_for_mask(
            mask,
            pixels_per_image=pixels_per_image,
            positive_fraction=positive_fraction,
            rng=rng,
        )

        features_flat = feature_maps.reshape(-1, feature_maps.shape[-1])
        labels_flat = mask.reshape(-1).astype(np.uint8)
        x_parts.append(features_flat[sampled_idx])
        y_parts.append(labels_flat[sampled_idx])

    x_train = np.concatenate(x_parts, axis=0)
    y_train = np.concatenate(y_parts, axis=0)

    if 0 < int(max_train_pixels) < x_train.shape[0]:
        keep_idx = rng.choice(x_train.shape[0], size=int(max_train_pixels), replace=False)
        x_train = x_train[keep_idx]
        y_train = y_train[keep_idx]

    return x_train, y_train


def predict_probability_for_image(
    model: RandomForestClassifier,
    image01: np.ndarray,
    *,
    chunk_size: int,
) -> np.ndarray:
    if chunk_size <= 0:
        raise ValueError("Prediction chunk size must be positive.")
    feature_maps = compute_feature_maps(image01)
    flat_features = feature_maps.reshape(-1, feature_maps.shape[-1])
    probs = np.empty(flat_features.shape[0], dtype=np.float32)

    for start in range(0, flat_features.shape[0], int(chunk_size)):
        end = min(start + int(chunk_size), flat_features.shape[0])
        probs[start:end] = model.predict_proba(flat_features[start:end])[:, 1]

    return probs.reshape(image01.shape)


def predict_mask_for_image(
    model: RandomForestClassifier,
    image01: np.ndarray,
    *,
    threshold: float,
    chunk_size: int,
) -> np.ndarray:
    probabilities = predict_probability_for_image(model, image01, chunk_size=chunk_size)
    return (probabilities > float(threshold)).astype(np.uint8)


def evaluate_random_forest(
    model: RandomForestClassifier,
    pairs: Sequence[ImageMaskPair],
    *,
    threshold: float,
    chunk_size: int,
    mask_threshold: float,
    save_masks_dir: Optional[Path] = None,
    threshold_grid: Optional[Sequence[float]] = None,
) -> dict[str, float]:
    dices: list[float] = []
    ious: list[float] = []
    counts = np.zeros(4, dtype=np.int64)
    sweep = BinaryThresholdSweep(threshold_grid) if threshold_grid is not None else None
    cached = []

    if save_masks_dir is not None:
        save_masks_dir.mkdir(parents=True, exist_ok=True)

    for pair in pairs:
        image = load_gray_float01(pair.image_path)
        target = load_binary_mask01(pair.mask_path, threshold=mask_threshold)
        probabilities = predict_probability_for_image(model, image, chunk_size=chunk_size)
        if probabilities.shape != target.shape:
            raise ValueError(f"Image/mask shapes differ for {pair.image_path}.")
        pred = probabilities > float(threshold)
        positive = target > 0.5
        counts += [
            np.count_nonzero(pred & positive),
            np.count_nonzero(pred & ~positive),
            np.count_nonzero(~pred & positive),
            np.count_nonzero(~pred & ~positive),
        ]
        dice, iou = binary_dice_iou_np(pred, target)
        dices.append(dice)
        ious.append(iou)

        if sweep is not None:
            sweep.update(probabilities, target)
            if save_masks_dir is not None:
                cached.append((pair.image_path.stem, probabilities))
        elif save_masks_dir is not None:
            out_path = save_masks_dir / f"{pair.image_path.stem}_rf_mask.png"
            cv2.imwrite(str(out_path), pred.astype(np.uint8) * 255)

    result = {
        "val_dice": float(np.mean(dices)),
        "val_iou": float(np.mean(ious)),
        **{
            f"val_{key}": value
            for key, value in binary_confusion_metrics(*counts).items()
            if key not in {"dice", "iou"}
        },
    }
    if sweep is not None:
        selected = sweep.best_f2()
        result["val_f2_tuned"] = float(selected["f2"])
        result["val_f2_threshold"] = float(selected["threshold"])
        result.update(
            {
                f"val_tuned_{key}": float(value)
                for key, value in selected.items()
                if key not in {"f2", "threshold"}
            }
        )
        for stem, probabilities in cached:
            cv2.imwrite(
                str(save_masks_dir / f"{stem}_rf_mask.png"),
                (probabilities > selected["threshold"]).astype(np.uint8) * 255,
            )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a per-pixel Random Forest mask model.")
    parser.add_argument("--train-image-dir", type=Path, default=Path("train/Imagenes"))
    parser.add_argument("--train-mask-dir", type=Path, default=Path("train/Mascaras"))
    parser.add_argument("--val-image-dir", type=Path)
    parser.add_argument("--val-mask-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/random_forest_pixel"))
    parser.add_argument("--image-ext", action="append", default=None)
    parser.add_argument("--mask-ext", action="append", default=None)
    parser.add_argument("--mask-threshold", type=float, default=127.0)
    parser.add_argument("--pixels-per-image", type=int, default=10000)
    parser.add_argument("--positive-fraction", type=float, default=0.5)
    parser.add_argument("--max-train-pixels", type=int, default=1000000)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tune-threshold", action="store_true")
    parser.add_argument(
        "--threshold-grid", type=float, nargs="+", default=list(DEFAULT_THRESHOLD_GRID)
    )
    parser.add_argument("--predict-chunk-size", type=int, default=500000)
    parser.add_argument("--save-val-masks", action="store_true")
    return parser


def _build_pair_splits(args: argparse.Namespace) -> tuple[list[ImageMaskPair], list[ImageMaskPair]]:
    image_exts = normalize_extensions(args.image_ext)
    mask_exts = normalize_extensions(args.mask_ext)

    if (args.val_image_dir is None) ^ (args.val_mask_dir is None):
        raise ValueError("--val-image-dir and --val-mask-dir must be used together.")

    train_pairs = pair_image_mask_paths(
        args.train_image_dir,
        args.train_mask_dir,
        image_exts=image_exts,
        mask_exts=mask_exts,
    )

    if args.val_image_dir is None:
        raise ValueError("Explicit tool-based validation directories are required.")
    val_pairs = pair_image_mask_paths(
        args.val_image_dir,
        args.val_mask_dir,
        image_exts=image_exts,
        mask_exts=mask_exts,
    )

    return train_pairs, val_pairs


def train_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.tune_threshold:
        BinaryThresholdSweep(args.threshold_grid)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                "model": "random_forest_pixel",
                "feature_names": list(FEATURE_NAMES),
                "args": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    train_pairs, val_pairs = _build_pair_splits(args)
    x_train, y_train = build_training_matrix(
        train_pairs,
        pixels_per_image=args.pixels_per_image,
        positive_fraction=args.positive_fraction,
        max_train_pixels=args.max_train_pixels,
        mask_threshold=args.mask_threshold,
        seed=args.seed,
    )
    if np.unique(y_train).size < 2:
        raise ValueError(
            "Random Forest training needs foreground and background pixels. "
            "Check masks or increase --pixels-per-image."
        )

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        class_weight="balanced_subsample",
        n_jobs=args.n_jobs,
        random_state=args.seed,
        verbose=1,
    )

    print("Model: random_forest_pixel")
    print(f"Train: {len(train_pairs)} images | Val: {len(val_pairs)} images")
    print(f"RF matrix: X={x_train.shape} | foreground={float(y_train.mean()):.4f}")
    model.fit(x_train, y_train)

    val_metrics = evaluate_random_forest(
        model,
        val_pairs,
        threshold=args.threshold,
        chunk_size=args.predict_chunk_size,
        mask_threshold=args.mask_threshold,
        save_masks_dir=(args.output_dir / "val_masks") if args.save_val_masks else None,
        threshold_grid=args.threshold_grid if args.tune_threshold else None,
    )

    print(f"val_dice={val_metrics['val_dice']:.4f} | " f"val_iou={val_metrics['val_iou']:.4f}")

    payload = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "threshold": float(val_metrics.get("val_f2_threshold", args.threshold)),
        "threshold_selection": "validation_f2" if args.tune_threshold else "fixed",
        "train_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "metrics": val_metrics,
    }
    model_path = args.output_dir / "best_random_forest_pixel.joblib"
    joblib.dump(payload, model_path)
    if args.tune_threshold:
        (args.output_dir / "selection_f2.json").write_text(
            json.dumps(
                {
                    "checkpoint": model_path.name,
                    "f2": val_metrics["val_f2_tuned"],
                    "threshold": payload["threshold"],
                    "threshold_grid": args.threshold_grid,
                    "scope": "validation_selection_not_independent_test",
                    "metrics": val_metrics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"F2 tuned={val_metrics['val_f2_tuned']:.4f} | threshold={payload['threshold']:.2f} | "
            f"recall={val_metrics['val_tuned_recall']:.4f} | "
            f"precision={val_metrics['val_tuned_precision']:.4f}"
        )

    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "model_path": str(model_path),
                "n_train_images": len(train_pairs),
                "n_val_images": len(val_pairs),
                "n_train_pixels": int(x_train.shape[0]),
                "positive_rate": float(y_train.mean()),
                "feature_names": list(FEATURE_NAMES),
                **val_metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"  -> Model saved to: {model_path}")
    return 0
