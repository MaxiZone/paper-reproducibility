"""Build the cropped development/test dataset used in the paper.

Input:  <originals>/Imagenes/<id>.tiff (16-bit) and <originals>/Mascaras/<id>.png,
        with identifiers such as "T1 (01)".
Output: <output>/{train,test}/{Imagenes,Mascaras}, the layout read by the training code.

Each image is aligned to its lower cutting edge and cropped to a 128-pixel strip
(see preprocessing/tooth_alignment.py); the same transform is applied to its mask.
The identifiers are sorted, shuffled with seed 26 and the first 20% (rounded up;
33 of 163) go to test.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import cv2

from preprocessing.tooth_alignment import align_and_crop_image_and_mask

SPLIT_SEED = 26
TEST_FRACTION = 0.2


def split_ids(ids: list[str]) -> tuple[list[str], list[str]]:
    """Return (development_ids, test_ids); global split, not stratified by tool."""
    ids = sorted(ids)
    random.Random(SPLIT_SEED).shuffle(ids)
    # 163 images -> 33 test. Truncation would give 32; ceil and round both give 33.
    n_test = math.ceil(TEST_FRACTION * len(ids))
    return ids[n_test:], ids[:n_test]


def crop_pair(image_path: Path, mask_path: Path):
    # IMREAD_COLOR converts 16-bit TIFFs to 8 bits (value >> 8), as in the original crops.
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise ValueError(f"Cannot read {image_path} or {mask_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    crop, crop_mask, _ = align_and_crop_image_and_mask(image_rgb, mask)
    return cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), crop_mask


def prepare(originals: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    images = {p.stem: p for p in (originals / "Imagenes").iterdir() if p.is_file()}
    masks = {p.stem: p for p in (originals / "Mascaras").iterdir() if p.is_file()}
    if images.keys() != masks.keys():
        raise ValueError(f"Image/mask identifiers differ: {sorted(images.keys() ^ masks.keys())}")

    development, test = split_ids(list(images))
    for split, ids in (("train", development), ("test", test)):
        image_dir = output / split / "Imagenes"
        mask_dir = output / split / "Mascaras"
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        for identity in ids:
            crop, crop_mask = crop_pair(images[identity], masks[identity])
            cv2.imwrite(str(image_dir / f"{identity}.tiff"), crop)
            cv2.imwrite(str(mask_dir / f"{identity}.png"), crop_mask)
        print(f"{split}: {len(ids)} pairs -> {output / split}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--originals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.originals, args.output)


if __name__ == "__main__":
    main()
