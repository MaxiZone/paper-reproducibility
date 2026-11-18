"""Evaluate the five final DeepLabV3+ ResNet-34 fits on the 33 test images at threshold 0.5.

Expects <results>/seed_<seed>/final_deeplabv3plus_resnet34.pth as written by training.final.
Metrics are computed per seed over the whole test set, then summarised as the mean
and sample SD (ddof=1) across the five seeds. Nothing is selected on test.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from analysis.evaluate import probability_maps
from analysis.geometry import UM_PER_PX_REFERENCE
from analysis.measurements import aggregate, morphology
from training.common.data import load_binary_mask01, pair_image_mask_paths
from training.common.torch_training import select_device
from training.comparison import SEEDS
from training.final import MODEL


def summarize_seeds(rows, metrics):
    """Mean and sample SD across seeds; undefined unless every seed defines the metric."""
    result = []
    for metric in metrics:
        finite = [float(r[metric]) for r in rows if math.isfinite(float(r[metric]))]
        complete = len(finite) == len(rows)
        result.append(
            dict(
                metric=metric,
                n_seeds_defined=len(finite),
                mean=statistics.mean(finite) if complete else None,
                std=statistics.stdev(finite) if complete else None,
            )
        )
    return result


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(data_root, results, output, device=None):
    data_root, results, output = Path(data_root), Path(results), Path(output)
    if output.exists():
        raise FileExistsError("Use a new evaluation directory")
    pairs = pair_image_mask_paths(data_root / "test/Imagenes", data_root / "test/Mascaras")
    truths = {pair.image_path.stem: load_binary_mask01(pair.mask_path) > 0.5 for pair in pairs}
    device = select_device(device)
    per_image, per_seed = [], []
    for seed in SEEDS:
        checkpoint = results / f"seed_{seed}" / f"final_{MODEL}.pth"
        rows = []
        for identity, probability in probability_maps(checkpoint, pairs, device):
            if probability.shape != truths[identity].shape:
                raise ValueError(f"Prediction/mask shape mismatch: {identity}")
            gt, pred = truths[identity], probability > 0.5
            row = morphology(identity, MODEL, gt, pred, UM_PER_PX_REFERENCE, boundaries=True)
            row.update(seed=seed, split="test")
            # Both masks empty: zero thickness error rather than an undefined value.
            if not (gt | pred).any():
                row.update(thickness_mae_union_um=0.0, thickness_bias_union_um=0.0)
            rows.append(row)
        per_image.extend(rows)
        per_seed.append(dict(seed=seed, **aggregate(rows, 0.5)))
        print(f"Evaluated seed {seed} on {len(rows)} test images", flush=True)
    metrics = ["iou", "dice", "f2", "recall", "precision", "fnr", "fpr", "macro_iou"]
    metrics += [k for k in per_seed[0] if k.endswith(("_mean_all", "_mean_positive"))]
    summary = summarize_seeds(per_seed, metrics)
    output.mkdir(parents=True)
    write_csv(output / "per_image.csv", per_image)
    write_csv(output / "per_seed.csv", per_seed)
    write_csv(output / "summary.csv", summary)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("data-root", "results", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device")
    a = parser.parse_args()
    evaluate(a.data_root, a.results, a.output, a.device)


if __name__ == "__main__":
    main()
