from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

DEFAULT_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


@dataclass(frozen=True)
class ImageMaskPair:
    image_path: Path
    mask_path: Path


def normalize_extensions(exts: Optional[Iterable[str]]) -> tuple[str, ...]:
    if not exts:
        return DEFAULT_IMAGE_EXTENSIONS

    parsed: list[str] = []
    for item in exts:
        for raw_ext in str(item).split(","):
            ext = raw_ext.strip().lower()
            if not ext:
                continue
            if not ext.startswith("."):
                ext = f".{ext}"
            parsed.append(ext)

    unique = tuple(dict.fromkeys(parsed))
    if not unique:
        raise ValueError("No valid image extensions were provided.")
    return unique


def pair_image_mask_paths(
    image_dir: str | Path,
    mask_dir: str | Path,
    *,
    image_exts: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS,
    mask_exts: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS,
) -> list[ImageMaskPair]:
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Mask directory does not exist: {mask_dir}")

    image_exts_l = tuple(ext.lower() for ext in image_exts)
    mask_exts_l = tuple(ext.lower() for ext in mask_exts)

    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in image_exts_l
    )

    mask_index = {
        path.stem: path
        for path in mask_dir.iterdir()
        if path.is_file() and path.suffix.lower() in mask_exts_l
    }

    pairs: list[ImageMaskPair] = []
    missing: list[str] = []
    for image_path in image_paths:
        mask_path = mask_index.get(image_path.stem)
        if mask_path is None:
            missing.append(image_path.name)
        else:
            pairs.append(ImageMaskPair(image_path=image_path, mask_path=mask_path))

    if missing:
        examples = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"Missing masks for {len(missing)} images. Examples: {examples}. "
            "Images and masks are paired by filename stem."
        )

    if not pairs:
        raise ValueError(f"No image/mask pairs found in {image_dir} and {mask_dir}.")

    return pairs


def split_pairs(
    pairs: Sequence[ImageMaskPair],
    *,
    val_split: float,
    seed: int,
) -> tuple[list[ImageMaskPair], list[ImageMaskPair]]:
    if len(pairs) < 2:
        raise ValueError("At least two image/mask pairs are needed to create a validation split.")
    if not 0.0 < float(val_split) < 1.0:
        raise ValueError("val_split must be between 0 and 1 when no val dirs are used.")

    n_items = len(pairs)
    n_val = max(1, int(round(n_items * float(val_split))))
    n_val = min(n_val, n_items - 1)

    rng = np.random.default_rng(seed)
    indices = np.arange(n_items)
    rng.shuffle(indices)

    val_idx = set(indices[:n_val].tolist())
    train_pairs = [pair for idx, pair in enumerate(pairs) if idx not in val_idx]
    val_pairs = [pair for idx, pair in enumerate(pairs) if idx in val_idx]
    return train_pairs, val_pairs


def load_gray_float01(path: str | Path) -> np.ndarray:
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"OpenCV could not read image: {path}")

    image = np.asarray(image)
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 1:
            image = image[:, :, 0]
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
    elif image.ndim != 2:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0

    image_f = image.astype(np.float32, copy=False)
    finite = image_f[np.isfinite(image_f)]
    if finite.size == 0:
        return np.zeros(image_f.shape, dtype=np.float32)

    low, high = np.percentile(finite, (1.0, 99.5))
    if high <= low:
        low = float(finite.min())
        high = float(finite.max())

    if high <= low:
        return np.zeros(image_f.shape, dtype=np.float32)

    image_f = (image_f - low) / (high - low)
    return np.clip(image_f, 0.0, 1.0).astype(np.float32)


def load_binary_mask01(path: str | Path, *, threshold: float = 127.0) -> np.ndarray:
    path = Path(path)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"OpenCV could not read mask: {path}")
    return (mask > float(threshold)).astype(np.float32)
