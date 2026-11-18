"""Final DeepLabV3+ ResNet-34 fits on all 130 development images (seeds 1000-1004).

Duration: median, over the 20 comparison runs of DeepLabV3+ ResNet-34 (4 folds x
seeds 1000-1004), of the epoch with the best validation IoU -> 30 epochs.
Learning rate: 1e-4 while the encoder is frozen (epochs 1-10), then a constant
5e-5. No validation data, early stopping or checkpoint selection: the weights
after the last epoch are the final model, evaluated at threshold 0.5.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import torch

from training.common import torch_training as training
from training.common.data import pair_image_mask_paths
from training.common.torch_models import build_model, set_encoder_trainable
from training.comparison import SEEDS, TOOLS
from training.models import MODELS

MODEL = "deeplabv3plus_resnet34"
EPOCHS = 30  # Value obtained with median_best_epoch() on the paper's comparison runs.


def best_iou_epoch(history: list[dict], min_delta: float) -> int:
    """First epoch whose validation IoU improves on the running best by > min_delta."""
    best, epoch = -math.inf, None
    for row in history:
        if float(row["val_iou"]) > best + min_delta:
            best, epoch = float(row["val_iou"]), int(row["epoch"])
    return epoch


def median_best_epoch(cv_results: Path, min_delta: float = 1e-4) -> int:
    """Median best-IoU epoch over <cv_results>/deeplabv3plus_resnet34/fold_*/seed_*."""
    epochs = []
    for tool in TOOLS:
        for seed in SEEDS:
            path = cv_results / MODEL / f"fold_{tool}" / f"seed_{seed}" / "history.csv"
            with path.open(encoding="utf-8-sig", newline="") as handle:
                epochs.append(best_iou_epoch(list(csv.DictReader(handle)), min_delta))
    return math.floor(statistics.median(epochs) + 0.5)  # half-up if the median is fractional


def train(data_root: Path, seed: int, output: Path, epochs: int = EPOCHS) -> int:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing run: {output}")
    spec = MODELS[MODEL]
    args = training.build_parser(spec).parse_args(
        ["--seed", str(seed), "--epochs", str(epochs), "--num-workers", "6"]
    )
    if epochs <= args.frozen_epochs:
        raise ValueError("The final fit must include epochs with the encoder unfrozen")
    training.set_seed(seed)
    device = training.select_device(None)
    pairs = pair_image_mask_paths(data_root / "train/Imagenes", data_root / "train/Mascaras")
    augmentation = {
        k.removeprefix("aug_"): v for k, v in vars(args).items() if k.startswith("aug_")
    }
    dataset = training.SegmentationDataset(
        pairs, mask_threshold=args.mask_threshold, augment=True, aug_params=augmentation
    )
    loader = training._make_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    model = build_model(spec, encoder_weights=args.encoder_weights).to(device)
    frozen = set_encoder_trainable(model, False)
    optimizer = training.build_optimizer(args, model, base_lr=args.lr)
    loss_fn = training.build_loss(args)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    output.mkdir(parents=True, exist_ok=True)
    serial_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config = dict(model=MODEL, n_train=len(pairs), epochs=epochs, args=serial_args)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Final {MODEL}: seed={seed} train={len(pairs)} epochs={epochs}", flush=True)

    for epoch in range(1, epochs + 1):
        if frozen and epoch == args.frozen_epochs + 1:
            set_encoder_trainable(model, True)
            optimizer = training.build_optimizer(
                args, model, base_lr=args.lr * args.unfrozen_lr_factor
            )
            frozen = False
        loss = training._train_one_epoch(
            model=model,
            loader=loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            grad_clip=args.grad_clip,
            amp_enabled=False,
            scaler=scaler,
        )
        if not math.isfinite(loss):
            raise ValueError("Non-finite training loss; no final model was saved")
        lr = training.current_lr(optimizer)
        training._append_history(
            output / "history.csv",
            dict(epoch=epoch, lr=lr, train_loss=loss, encoder_frozen=frozen),
        )
        print(f"Epoch {epoch:02d}/{epochs} lr={lr:.2e} train_loss={loss:.6f}", flush=True)

    torch.save(
        dict(
            model_state=model.state_dict(),
            model_name=MODEL,
            architecture=spec.architecture,
            encoder_name=spec.encoder_name,
            encoder_weights=args.encoder_weights,
            in_channels=spec.in_channels,
            classes=spec.classes,
            decoder_segmentation_channels=spec.decoder_segmentation_channels,
            epoch=epochs,
            seed=seed,
            threshold=0.5,
            train_args=serial_args,
        ),
        output / f"final_{MODEL}.pth",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--epochs", type=int, default=EPOCHS)
    duration.add_argument(
        "--cv-results", type=Path, help="derive the duration from your own comparison runs"
    )
    args = parser.parse_args()
    epochs = median_best_epoch(args.cv_results) if args.cv_results else args.epochs
    return train(args.data_root, args.seed, args.output, epochs)


if __name__ == "__main__":
    raise SystemExit(main())
