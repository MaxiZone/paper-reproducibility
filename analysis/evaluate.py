"""Evaluate comparison or finalist checkpoints on their validation folds at threshold 0.5.

Expects <results>/<model>/fold_<tool>/seed_<seed>/ as written by training.comparison.
Only <data-root>/train is read.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from torch.utils.data import DataLoader
from training.comparison import FINALIST_SEEDS, FINALISTS, MODELS, SEEDS, TOOLS
from training.comparison import development_files, fold_ids
from training.common.data import ImageMaskPair, load_binary_mask01, load_gray_float01
from training.common.torch_training import (
    SegmentationDataset,
    collate_pad_to_multiple,
    select_device,
)
from training.common.torch_models import ModelSpec, build_model
from training.common.random_forest_training import predict_probability_for_image
from analysis.measurements import morphology, aggregate
from analysis.geometry import UM_PER_PX_REFERENCE


def probability_maps(checkpoint, pairs, device):
    """FP32 neural inference, batch 2, same padding/cropping as the seed analysis."""
    if checkpoint.suffix == ".joblib":
        payload = joblib.load(checkpoint)
        for pair in pairs:
            yield (
                pair.image_path.stem,
                predict_probability_for_image(
                    payload["model"], load_gray_float01(pair.image_path), chunk_size=500000
                ),
            )
        return
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    spec = ModelSpec(
        name=payload["model_name"],
        architecture=payload["architecture"],
        encoder_name=payload.get("encoder_name"),
        in_channels=payload["in_channels"],
        classes=payload["classes"],
        decoder_segmentation_channels=payload.get("decoder_segmentation_channels"),
    )
    model = build_model(spec, encoder_weights=None).to(device).eval()
    model.load_state_dict(payload["model_state"], strict=True)
    loader = DataLoader(
        SegmentationDataset(pairs, augment=False),
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_pad_to_multiple,
    )
    with torch.inference_mode():
        for images, _, paths, _ in loader:
            probabilities = torch.sigmoid(model(images.to(device)).float()).cpu().numpy()[:, 0]
            for index, path in enumerate(paths):
                shape = load_gray_float01(Path(path)).shape
                yield (Path(path).stem, probabilities[index, : shape[0], : shape[1]])


def evaluate(data_root, results, output, mode, checkpoint_policy, device=None, sweep=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new evaluation directory")
    files = development_files(Path(data_root))
    if mode == "seeds":
        models, tools, seeds = FINALISTS, ("T1",), FINALIST_SEEDS
    else:
        models, tools, seeds = MODELS, TOOLS, SEEDS
    device = select_device(device)
    output.mkdir(parents=True)
    per_image, per_run, curves, audit = ([], [], [], [])
    thresholds = np.arange(101, dtype=np.float32) / 100 if sweep else [0.5]
    for model in models:
        for tool in tools:
            val_ids = fold_ids(files, tool)[1]
            fold = {"tool": tool, "val_ids": val_ids}
            pairs = [ImageMaskPair(*files[i]) for i in val_ids]
            truths = {p.image_path.stem: load_binary_mask01(p.mask_path) > 0.5 for p in pairs}
            for seed in seeds:
                directory = Path(results) / model / f"fold_{tool}" / f"seed_{seed}"
                filename = (
                    "best_random_forest_pixel.joblib"
                    if model == "random_forest_pixel"
                    else f"{checkpoint_policy}_{model}.pth"
                )
                checkpoint = directory / filename
                payload = (
                    joblib.load(checkpoint)
                    if model == "random_forest_pixel"
                    else torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
                )
                if payload["train_args"]["seed"] != seed or (
                    model != "random_forest_pixel" and payload["model_name"] != model
                ):
                    raise ValueError(f"Checkpoint identity mismatch: {checkpoint}")
                epoch = payload.get("epoch")
                del payload
                probabilities = dict(probability_maps(checkpoint, pairs, device))
                masks = {}
                for threshold in thresholds:
                    rows = []
                    for identity in fold["val_ids"]:
                        pred = probabilities[identity] > threshold
                        row = morphology(
                            identity,
                            model,
                            truths[identity],
                            pred,
                            UM_PER_PX_REFERENCE,
                            boundaries=bool(threshold == 0.5),
                        )
                        row["split"] = "development_" + fold["tool"]
                        rows.append(row)
                        if threshold == 0.5:
                            masks[identity] = pred
                            per_image.append(dict(seed=seed, fold=fold["tool"], **row))
                    summary = aggregate(rows, float(threshold))
                    item = dict(model=model, seed=seed, fold=fold["tool"], epoch=epoch, **summary)
                    if threshold == 0.5:
                        per_run.append(item)
                    if sweep:
                        curves.append(
                            dict(
                                **item,
                                mae_positive_um=summary["thickness_mae_union_um_mean_positive"],
                                selection_mae_all_um=summary["thickness_mae_union_um_mean_all"],
                            )
                        )
                (output / "masks").mkdir(exist_ok=True)
                np.savez_compressed(
                    output / "masks" / f"{model}_{fold['tool']}_{seed}.npz", **masks
                )
                audit.append(
                    dict(
                        model=model,
                        seed=seed,
                        fold=fold["tool"],
                        checkpoint=str(checkpoint),
                        epoch=epoch,
                    )
                )
                print(f"Evaluated {model} {fold['tool']} seed {seed}", flush=True)
    (output / "tables").mkdir()
    pd.DataFrame(per_run).to_csv(output / "tables/per_seed.csv", index=False)
    pd.DataFrame(per_image).to_csv(output / "tables/per_image.csv", index=False)
    if sweep:
        pd.DataFrame(curves).to_csv(output / "tables/threshold_curves.csv", index=False)
    provenance = dict(
        mode=mode,
        threshold=0.5,
        scale_um_per_px=UM_PER_PX_REFERENCE,
        checkpoint_policy=checkpoint_policy,
        checkpoints=audit,
        device=str(device),
        torch_version=str(torch.__version__),
        precision="FP32; numerical results may vary across devices and libraries",
    )
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "results", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=("comparison", "seeds"), required=True)
    p.add_argument("--checkpoint-policy", choices=("best", "best_f2"), required=True)
    p.add_argument("--device")
    p.add_argument("--sweep", action="store_true")
    a = p.parse_args()
    evaluate(a.data_root, a.results, a.output, a.mode, a.checkpoint_policy, a.device, a.sweep)


if __name__ == "__main__":
    main()
