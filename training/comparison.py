"""Run one leave-one-tool-out training job: (model, held-out tool, seed).

Model comparison: 7 models x folds T1-T4 x seeds 1000-1004 (140 jobs).
Finalist seed study: segformer_b2 and deeplabv3plus_resnet34, --fold T1,
seeds 2000-2149, with the extra argument --checkpoint-policy f2.

Arguments not recognised here are passed unchanged to the trainer.
Only <data-root>/train is read; the test images are never used.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import tempfile

from training.models import MODELS as NEURAL_MODELS
from training.train import train

MODELS = (*NEURAL_MODELS, "random_forest_pixel")
TOOLS = ("T1", "T2", "T3", "T4")
SEEDS = (1000, 1001, 1002, 1003, 1004)
FINALISTS = ("segformer_b2", "deeplabv3plus_resnet34")
FINALIST_SEEDS = tuple(range(2000, 2150))


def tool_of(identity: str) -> str:
    match = re.fullmatch(r"(T[1-4])\s+\(\d+\)", identity)
    if match is None:
        raise ValueError(f"Cannot infer the tool from image name {identity!r}")
    return match[1]


def development_files(data_root: Path) -> dict[str, tuple[Path, Path]]:
    """Map image identifier -> (image path, mask path) for <data-root>/train."""
    images = {p.stem: p for p in (data_root / "train/Imagenes").iterdir() if p.is_file()}
    masks = {p.stem: p for p in (data_root / "train/Mascaras").iterdir() if p.is_file()}
    if not images or images.keys() != masks.keys():
        raise ValueError(f"Images and masks in {data_root / 'train'} do not match")
    return {identity: (images[identity], masks[identity]) for identity in sorted(images)}


def fold_ids(identities, tool: str) -> tuple[list[str], list[str]]:
    """Return (train_ids, validation_ids) with `tool` held out."""
    if tool not in TOOLS:
        raise ValueError(f"Unknown tool {tool}")
    identities = sorted(identities)
    return (
        [i for i in identities if tool_of(i) != tool],
        [i for i in identities if tool_of(i) == tool],
    )


def training_args(model: str, seed: int) -> list[str]:
    """Settings of the paper's comparison runs (Section 'Training Protocol')."""
    args = ["--seed", str(seed), "--threshold", "0.5", "--tune-threshold"]
    if model == "random_forest_pixel":
        return args + ["--save-val-masks"]
    args += [
        "--batch-size", "2",
        "--epochs", "200",
        "--frozen-epochs", "0" if model == "unet_simple" else "10",
        "--lr", "0.0001",
        "--weight-decay", "0.01",
        "--encoder-lr-factor", "1.0",
        "--bce-weight", "0.5",
        "--tversky-weight", "0.5",
        "--tversky-alpha", "0.2",
        "--tversky-beta", "0.8",
        "--tversky-gamma", "1.0",
        "--augment",
        "--early-stopping-monitor", "val_f2_tuned",
        "--early-stopping-patience", "20",
        "--early-stopping-min-delta", "0.0001",
        "--min-epochs-before-stop", "20",
        # Worker count changes the augmentation random streams; 6 matches the paper runs.
        "--num-workers", "6",
    ]  # fmt: skip
    if model == "segformer_b2":
        args += ["--decoder-segmentation-channels", "256"]
    return args


def run(data_root: Path, model: str, tool: str, seed: int, output: Path, extra=()) -> int:
    if model not in MODELS:
        raise ValueError(f"Unknown model {model}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to mix results with a previous run: {output}")
    files = development_files(data_root)
    with tempfile.TemporaryDirectory(prefix="fold-") as temporary:
        fold_root = Path(temporary)
        argv = training_args(model, seed)
        for role, ids in zip(("train", "val"), fold_ids(files, tool)):
            for kind, index in (("image", 0), ("mask", 1)):
                folder = fold_root / role / ("Imagenes" if kind == "image" else "Mascaras")
                folder.mkdir(parents=True)
                for identity in ids:
                    shutil.copy2(files[identity][index], folder)
                argv += [f"--{role}-{kind}-dir", str(folder)]
        return train(model, [*argv, "--output-dir", str(output), *extra])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--fold", choices=TOOLS, required=True, help="held-out tool")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args, extra = parser.parse_known_args()
    return run(args.data_root, args.model, args.fold, args.seed, args.output, extra)


if __name__ == "__main__":
    raise SystemExit(main())
