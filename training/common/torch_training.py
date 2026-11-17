from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import (
    ImageMaskPair,
    load_binary_mask01,
    load_gray_float01,
    normalize_extensions,
    pair_image_mask_paths,
)
from .torch_models import ModelSpec, build_model, parse_optional_string, set_encoder_trainable
from .metrics import BinaryThresholdSweep, DEFAULT_THRESHOLD_GRID, binary_confusion_metrics


class SegmentationDataset(Dataset):
    def __init__(
        self,
        pairs: Sequence[ImageMaskPair],
        *,
        mask_threshold: float = 127.0,
        augment: bool = False,
        aug_params: Optional[dict[str, float]] = None,
    ) -> None:
        self.pairs = list(pairs)
        self.mask_threshold = float(mask_threshold)
        self.augment = bool(augment)
        self.aug_params = aug_params or {}

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        pair = self.pairs[idx]
        image = load_gray_float01(pair.image_path)
        mask = load_binary_mask01(pair.mask_path, threshold=self.mask_threshold)
        if image.shape != mask.shape:
            raise ValueError(
                f"Image/mask shapes differ for {pair.image_path}: {image.shape} != {mask.shape}"
            )

        if self.augment:
            image, mask = apply_train_augmentations(image, mask, **self.aug_params)

        image_t = torch.from_numpy(image[None, ...].astype(np.float32, copy=False))
        mask_t = torch.from_numpy(mask[None, ...].astype(np.float32, copy=False))
        return image_t, mask_t, str(pair.image_path)


def _maybe(prob: float) -> bool:
    return random.random() < float(prob)


def apply_train_augmentations(
    image01: np.ndarray,
    mask01: np.ndarray,
    *,
    hflip_p: float = 0.5,
    vflip_p: float = 0.2,
    rotate_p: float = 0.5,
    rotate_deg: float = 10.0,
    brightness_contrast_p: float = 0.5,
    brightness: float = 0.10,
    contrast: float = 0.10,
    noise_p: float = 0.2,
    noise_std: float = 0.02,
    blur_p: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(image01, dtype=np.float32)
    mask = (np.asarray(mask01) > 0).astype(np.float32)

    if _maybe(hflip_p):
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)

    if _maybe(vflip_p):
        image = cv2.flip(image, 0)
        mask = cv2.flip(mask, 0)

    if float(rotate_deg) > 0.0 and _maybe(rotate_p):
        h, w = image.shape[:2]
        angle = random.uniform(-float(rotate_deg), float(rotate_deg))
        center = ((w - 1) * 0.5, (h - 1) * 0.5)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(
            image,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        mask = cv2.warpAffine(
            mask,
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    if _maybe(brightness_contrast_p):
        alpha = 1.0 + random.uniform(-float(contrast), float(contrast))
        beta = random.uniform(-float(brightness), float(brightness))
        image = np.clip(image * alpha + beta, 0.0, 1.0)

    if float(noise_std) > 0.0 and _maybe(noise_p):
        noise = np.random.normal(0.0, float(noise_std), size=image.shape).astype(np.float32)
        image = np.clip(image + noise, 0.0, 1.0)

    if _maybe(blur_p):
        image = cv2.GaussianBlur(image, (3, 3), 0)

    mask = (mask > 0.5).astype(np.float32)
    return image.astype(np.float32, copy=False), mask


def _round_up_to_multiple(value: int, multiple: int) -> int:
    return ((int(value) + int(multiple) - 1) // int(multiple)) * int(multiple)


def collate_pad_to_multiple(batch, *, multiple: int = 32):
    images, masks, paths = zip(*batch)

    max_h = max(t.shape[-2] for t in images)
    max_w = max(t.shape[-1] for t in images)
    target_h = _round_up_to_multiple(max_h, multiple)
    target_w = _round_up_to_multiple(max_w, multiple)

    padded_images = []
    padded_masks = []
    valid_pixels = []
    for image, mask in zip(images, masks):
        pad_h = target_h - image.shape[-2]
        pad_w = target_w - image.shape[-1]
        padding = (0, pad_w, 0, pad_h)
        padded_images.append(F.pad(image, padding, mode="constant", value=0.0))
        padded_masks.append(F.pad(mask, padding, mode="constant", value=0.0))
        valid_pixels.append(F.pad(torch.ones_like(mask, dtype=torch.bool), padding, value=False))

    return (
        torch.stack(padded_images, dim=0),
        torch.stack(padded_masks, dim=0),
        paths,
        torch.stack(valid_pixels, dim=0),
    )


def valid_pixel_weights(targets: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
    return (
        torch.ones_like(targets, dtype=torch.float32) if valid_mask is None else valid_mask.float()
    )


def masked_bce(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    # Reduce in float32, including under autocast, and give each image equal weight.
    values = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    numerator = (values * weights).flatten(start_dim=1).sum(dim=1)
    denominator = weights.flatten(start_dim=1).sum(dim=1).clamp_min(1.0)
    return (numerator / denominator).mean()


class TverskyLoss(nn.Module):
    def __init__(
        self,
        *,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 1.0,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.eps = float(eps)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weights = valid_pixel_weights(targets, valid_mask)
        probs_f = (torch.sigmoid(logits.float()) * weights).flatten(start_dim=1)
        targets_f = (targets.float() * weights).flatten(start_dim=1)

        tp = (probs_f * targets_f).sum(dim=1)
        fp = (probs_f * (1.0 - targets_f)).sum(dim=1)
        fn = ((1.0 - probs_f) * targets_f).sum(dim=1)

        score = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        loss = 1.0 - score
        if self.gamma != 1.0:
            loss = torch.pow(loss, self.gamma)
        return loss.mean()


class BCETverskyLoss(nn.Module):
    def __init__(
        self, *, alpha: float, beta: float, gamma: float, bce_weight: float, tversky_weight: float
    ) -> None:
        super().__init__()
        self.tversky = TverskyLoss(alpha=alpha, beta=beta, gamma=gamma)
        self.bce_weight = float(bce_weight)
        self.tversky_weight = float(tversky_weight)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weights = valid_pixel_weights(targets, valid_mask)
        return self.bce_weight * masked_bce(
            logits, targets, weights
        ) + self.tversky_weight * self.tversky(logits, targets, valid_mask)


def build_loss(args: argparse.Namespace) -> nn.Module:
    return BCETverskyLoss(
        alpha=args.tversky_alpha,
        beta=args.tversky_beta,
        gamma=args.tversky_gamma,
        bce_weight=args.bce_weight,
        tversky_weight=args.tversky_weight,
    )


@torch.inference_mode()
def dice_iou_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    threshold: float = 0.5,
    eps: float = 1e-7,
    valid_mask: Optional[torch.Tensor] = None,
) -> tuple[float, float]:
    weights = valid_pixel_weights(targets, valid_mask)
    probs = torch.sigmoid(logits.float())
    preds = (probs > float(threshold)).float() * weights

    preds_f = preds.flatten(start_dim=1)
    targets_f = (targets.float() * weights).flatten(start_dim=1)

    inter = (preds_f * targets_f).sum(dim=1)
    union = (preds_f + targets_f - preds_f * targets_f).sum(dim=1)

    dice = (2.0 * inter + eps) / (preds_f.sum(dim=1) + targets_f.sum(dim=1) + eps)
    iou = (inter + eps) / (union + eps)
    return float(dice.mean().item()), float(iou.mean().item())


def confusion_counts_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    threshold: float = 0.5,
    valid_mask: Optional[torch.Tensor] = None,
) -> tuple[int, int, int, int]:
    probs = torch.sigmoid(logits.float())
    preds = probs > float(threshold)
    target_mask = targets > 0.5

    valid = torch.ones_like(target_mask) if valid_mask is None else valid_mask.bool()
    tp = int((preds & target_mask & valid).sum().item())
    fp = int((preds & ~target_mask & valid).sum().item())
    fn = int((~preds & target_mask & valid).sum().item())
    tn = int((~preds & ~target_mask & valid).sum().item())
    return tp, fp, fn, tn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: Optional[str]) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def validate_train_args(args: argparse.Namespace) -> None:
    if args.early_stopping_monitor == "val_f2_tuned" and not args.tune_threshold:
        raise ValueError("--early-stopping-monitor val_f2_tuned requires --tune-threshold.")
    if not 0 <= args.threshold <= 1:
        raise ValueError("--threshold must be in [0, 1].")
    if args.tune_threshold:
        BinaryThresholdSweep(args.threshold_grid)
    if args.lr <= 0 or args.encoder_lr_factor <= 0 or args.unfrozen_lr_factor <= 0:
        raise ValueError("Learning rates and learning-rate factors must be positive.")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay must be >= 0.")
    if args.decoder_segmentation_channels is not None and args.decoder_segmentation_channels <= 0:
        raise ValueError("--decoder-segmentation-channels must be positive.")
    if args.batch_size <= 0 or args.epochs <= 0 or args.frozen_epochs < 0:
        raise ValueError("Batch size and epochs must be positive; frozen epochs must be >= 0.")
    min_selection = int(getattr(args, "min_epoch_for_f2_selection", 1))
    if not 1 <= min_selection <= args.epochs:
        raise ValueError("--min-epoch-for-f2-selection must be between 1 and --epochs.")
    if min_selection > 1 and args.early_stopping_monitor not in {"val_f2", "val_f2_tuned"}:
        raise ValueError("Delayed F2 selection requires an F2 early-stopping monitor.")
    if args.bce_weight < 0 or args.tversky_weight < 0 or args.bce_weight + args.tversky_weight <= 0:
        raise ValueError("Loss weights must be nonnegative with a positive sum.")
    if args.lr_scheduler == "plateau":
        if not 0.0 < args.lr_factor < 1.0:
            raise ValueError("--lr-factor must be in the interval (0, 1).")
        if args.lr_patience < 0:
            raise ValueError("--lr-patience must be >= 0.")
        if args.lr_cooldown < 0:
            raise ValueError("--lr-cooldown must be >= 0.")
        if args.min_lr < 0.0:
            raise ValueError("--min-lr must be >= 0.")
    if args.tversky_alpha < 0 or args.tversky_beta <= args.tversky_alpha or args.tversky_gamma <= 0:
        raise ValueError("Tversky requires 0 <= alpha < beta and gamma > 0.")


def build_optimizer(
    args: argparse.Namespace, model: nn.Module, *, base_lr: float
) -> torch.optim.Optimizer:
    encoder = getattr(model, "encoder", None)
    encoder_ids = {id(p) for p in encoder.parameters()} if encoder is not None else set()
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
    encoder_params = [p for p in model.parameters() if p.requires_grad and id(p) in encoder_ids]
    groups = []
    # Keep the decoder first so the historical `lr` column keeps its meaning.
    if head_params:
        groups.append({"params": head_params, "lr": base_lr, "name": "decoder"})
    if encoder_params:
        groups.append(
            {"params": encoder_params, "lr": base_lr * args.encoder_lr_factor, "name": "encoder"}
        )
    return torch.optim.AdamW(groups, lr=base_lr, weight_decay=args.weight_decay)


def build_scheduler(
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer,
) -> Optional[torch.optim.lr_scheduler.ReduceLROnPlateau]:
    if args.lr_scheduler == "none":
        return None

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.lr_factor,
        patience=args.lr_patience,
        threshold=args.early_stopping_min_delta,
        threshold_mode="abs",
        cooldown=args.lr_cooldown,
        min_lr=args.min_lr,
    )


def current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def build_parser(spec: ModelSpec) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Train {spec.name} for binary mask segmentation.")
    parser.add_argument("--train-image-dir", type=Path, default=Path("train/Imagenes"))
    parser.add_argument("--train-mask-dir", type=Path, default=Path("train/Mascaras"))
    parser.add_argument("--val-image-dir", type=Path)
    parser.add_argument("--val-mask-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=spec.default_output_dir)
    parser.add_argument("--image-ext", action="append", default=None)
    parser.add_argument("--mask-ext", action="append", default=None)
    parser.add_argument("--mask-threshold", type=float, default=127.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--frozen-epochs", type=int, default=spec.freeze_encoder_epochs)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="AdamW regularization (previous implicit default: 0.01).",
    )
    parser.add_argument(
        "--encoder-lr-factor",
        type=float,
        default=1.0,
        help="Encoder LR relative to decoder LR after unfreezing.",
    )
    parser.add_argument("--unfrozen-lr-factor", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--tune-threshold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Select an F2 threshold on validation each epoch; not an independent test.",
    )
    parser.add_argument(
        "--threshold-grid", type=float, nargs="+", default=list(DEFAULT_THRESHOLD_GRID)
    )
    parser.add_argument("--encoder-weights", default=spec.encoder_weights)
    parser.add_argument(
        "--decoder-segmentation-channels",
        type=int,
        default=spec.decoder_segmentation_channels,
        help="SegFormer decoder width, e.g. 256 or 768; not a ResNet/UNet option.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--tversky-alpha", type=float, default=0.2)
    parser.add_argument("--tversky-beta", type=float, default=0.8)
    parser.add_argument("--tversky-gamma", type=float, default=1.0)
    parser.add_argument("--bce-weight", type=float, default=0.5)
    parser.add_argument(
        "--tversky-weight", type=float, default=0.5, help="Tversky weight for --loss bce_tversky."
    )
    parser.add_argument(
        "--checkpoint-policy",
        choices=("comparison", "f2"),
        default="comparison",
        help="comparison saves IoU and F2 checkpoints; f2 saves only the F2 checkpoint.",
    )
    parser.add_argument(
        "--save-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable .pth checkpoint writing. History and config are always saved.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=20,
        help="Stop if the monitored metric does not improve after N epochs. 0 disables it.",
    )
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument(
        "--early-stopping-monitor",
        choices=("val_f2", "val_f2_tuned"),
        default="val_f2_tuned",
    )
    parser.add_argument("--min-epochs-before-stop", type=int, default=20)
    parser.add_argument(
        "--min-epoch-for-f2-selection",
        type=int,
        default=1,
        help="First eligible F2 checkpoint epoch (inclusive). Earlier F2 values do not "
        "set the selection/early-stopping baseline or feed the scheduler. Default 1 preserves prior behavior.",
    )
    parser.add_argument(
        "--lr-scheduler",
        choices=("none", "plateau"),
        default="plateau",
    )
    parser.add_argument("--lr-patience", type=int, default=6)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-cooldown", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aug-hflip-p", type=float, default=0.5)
    parser.add_argument("--aug-vflip-p", type=float, default=0.2)
    parser.add_argument("--aug-rotate-p", type=float, default=0.5)
    parser.add_argument("--aug-rotate-deg", type=float, default=10.0)
    parser.add_argument("--aug-brightness-contrast-p", type=float, default=0.5)
    parser.add_argument("--aug-brightness", type=float, default=0.10)
    parser.add_argument("--aug-contrast", type=float, default=0.10)
    parser.add_argument("--aug-noise-p", type=float, default=0.2)
    parser.add_argument("--aug-noise-std", type=float, default=0.02)
    parser.add_argument("--aug-blur-p", type=float, default=0.15)
    parser.set_defaults(loss="bce_tversky", checkpoint_optimizer_state=False)
    return parser


def _build_datasets(args: argparse.Namespace) -> tuple[SegmentationDataset, SegmentationDataset]:
    image_exts = normalize_extensions(args.image_ext)
    mask_exts = normalize_extensions(args.mask_ext)
    aug_params = {
        "hflip_p": args.aug_hflip_p,
        "vflip_p": args.aug_vflip_p,
        "rotate_p": args.aug_rotate_p,
        "rotate_deg": args.aug_rotate_deg,
        "brightness_contrast_p": args.aug_brightness_contrast_p,
        "brightness": args.aug_brightness,
        "contrast": args.aug_contrast,
        "noise_p": args.aug_noise_p,
        "noise_std": args.aug_noise_std,
        "blur_p": args.aug_blur_p,
    }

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

    return (
        SegmentationDataset(
            train_pairs,
            mask_threshold=args.mask_threshold,
            augment=args.augment,
            aug_params=aug_params,
        ),
        SegmentationDataset(val_pairs, mask_threshold=args.mask_threshold),
    )


def _make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    drop_last: bool = False,
) -> DataLoader:
    if drop_last and len(dataset) < batch_size:
        raise ValueError(
            "Training dataset is smaller than batch_size: drop_last would leave no batches."
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_pad_to_multiple,
        drop_last=drop_last,
    )


def _train_one_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    amp_enabled: bool,
    scaler: torch.cuda.amp.GradScaler,
) -> float:
    model.train()
    total_loss = 0.0
    n_images = 0

    for x, y, _paths, valid_mask in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        autocast_device = "cuda" if amp_enabled else "cpu"
        with torch.amp.autocast(device_type=autocast_device, enabled=amp_enabled):
            logits = model(x)
            loss = loss_fn(logits, y, valid_mask)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.item()) * x.shape[0]
        n_images += x.shape[0]

    return total_loss / max(1, n_images)


@torch.inference_mode()
def _validate(
    *,
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    threshold: float,
    amp_enabled: bool,
    threshold_grid: Optional[Sequence[float]] = None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0
    n_images = 0
    sweep = BinaryThresholdSweep(threshold_grid) if threshold_grid is not None else None

    for x, y, _paths, valid_mask in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        autocast_device = "cuda" if amp_enabled else "cpu"
        with torch.amp.autocast(device_type=autocast_device, enabled=amp_enabled):
            logits = model(x)
            loss = loss_fn(logits, y, valid_mask)

        dice, iou = dice_iou_from_logits(logits, y, threshold=threshold, valid_mask=valid_mask)
        tp, fp, fn, tn = confusion_counts_from_logits(
            logits, y, threshold=threshold, valid_mask=valid_mask
        )
        if sweep is not None:
            sweep.update(
                torch.sigmoid(logits.float())[valid_mask].cpu().numpy(),
                y[valid_mask].cpu().numpy(),
            )
        total_loss += float(loss.item()) * x.shape[0]
        total_dice += dice * x.shape[0]
        total_iou += iou * x.shape[0]
        n_images += x.shape[0]
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

    n_images = max(1, n_images)
    eps = 1e-7
    recall = total_tp / (total_tp + total_fn + eps)
    precision = total_tp / (total_tp + total_fp + eps)
    fnr = total_fn / (total_tp + total_fn + eps)
    fpr = total_fp / (total_fp + total_tn + eps)
    result = {
        "val_loss": total_loss / n_images,
        "val_dice": total_dice / n_images,
        "val_iou": total_iou / n_images,
        "val_recall": recall,
        "val_precision": precision,
        "val_fnr": fnr,
        "val_fpr": fpr,
        "val_tp": float(total_tp),
        "val_fp": float(total_fp),
        "val_fn": float(total_fn),
        "val_tn": float(total_tn),
        "val_f2": binary_confusion_metrics(total_tp, total_fp, total_fn, total_tn)["f2"],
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
    return result


def _append_history(path: Path, row: dict[str, float | int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    spec: ModelSpec,
    args: argparse.Namespace,
    epoch: int,
    best_val_iou: float,
    metrics: dict[str, float],
    scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None,
    decision_threshold: Optional[float] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "model_name": spec.name,
        "architecture": spec.architecture,
        "encoder_name": spec.encoder_name,
        "encoder_weights": parse_optional_string(args.encoder_weights),
        "in_channels": spec.in_channels,
        "classes": spec.classes,
        "decoder_segmentation_channels": spec.decoder_segmentation_channels,
        "valid_pixels_only": True,
        "train_drop_last": True,
        "validation_drop_last": False,
        "threshold": float(args.threshold if decision_threshold is None else decision_threshold),
        "threshold_selection": "validation_f2" if decision_threshold is not None else "fixed",
        "epoch": int(epoch),
        "best_val_iou": float(best_val_iou),
        "metrics": metrics,
        "train_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    payload["optimizer_state_saved"] = False
    torch.save(payload, path)


def train_main(spec: ModelSpec, argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser(spec)
    args = parser.parse_args(argv)

    validate_train_args(args)
    if spec.architecture == "deeplabv3plus" and args.batch_size < 2:
        raise ValueError(
            "DeepLabV3+ requires batch_size >= 2 for the ASPP BatchNorm during training."
        )
    if args.decoder_segmentation_channels is not None and spec.architecture != "segformer":
        raise ValueError("--decoder-segmentation-channels is only supported for SegFormer.")
    spec = replace(spec, decoder_segmentation_channels=args.decoder_segmentation_channels)
    set_seed(args.seed)
    device = select_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "valid_pixels_only": True,
                "train_drop_last": True,
                "validation_drop_last": False,
                "metric_aggregation": "image_mean_overlap_and_global_pixel_confusion",
                "model_spec": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in asdict(spec).items()
                },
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

    train_ds, val_ds = _build_datasets(args)
    pin_memory = device.type == "cuda"
    train_loader = _make_loader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = _make_loader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    model = build_model(spec, encoder_weights=args.encoder_weights).to(device)
    loss_fn = build_loss(args)

    frozen_encoder = False
    if int(args.frozen_epochs) > 0:
        frozen_encoder = set_encoder_trainable(model, False)

    optimizer = build_optimizer(args, model, base_lr=float(args.lr))
    scheduler = build_scheduler(args, optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_iou = -1.0
    best_f2 = -float("inf")
    best_monitor_score = -float("inf")
    no_improve_epochs = 0

    history_path = args.output_dir / "history.csv"
    best_path = args.output_dir / f"best_{spec.name}.pth"
    best_f2_path = args.output_dir / f"best_f2_{spec.name}.pth"

    print(f"Modelo: {spec.name}")
    print(f"Device: {device} | amp={amp_enabled}")
    print(
        f"Loss: {args.loss} | alpha={args.tversky_alpha} beta={args.tversky_beta} gamma={args.tversky_gamma}"
    )
    print(f"Train: {len(train_ds)} imagenes | Val: {len(val_ds)} imagenes")
    print(
        f"Train drop_last=True: {len(train_ds) // args.batch_size * args.batch_size} images/epoch "
        f"({len(train_ds) % args.batch_size} omitted after shuffling) | Validation drop_last=False"
    )
    print(
        f"Parameters: {sum(p.numel() for p in model.parameters()):,} | AdamW weight_decay={args.weight_decay}"
    )
    print(f"Encoder LR factor: {args.encoder_lr_factor} | padding excluded from loss and metrics")
    if args.tune_threshold:
        print(f"Threshold selection: validation F2 over {len(args.threshold_grid)} thresholds")
    if frozen_encoder:
        print(f"Encoder congelado durante {args.frozen_epochs} epocas")
    if args.augment:
        print("Augmentations: enabled")
    if args.min_epoch_for_f2_selection > 1:
        print(
            f"F2 selection and patience baseline start at epoch {args.min_epoch_for_f2_selection}; "
            "earlier metrics are diagnostic only"
        )

    for epoch in range(1, int(args.epochs) + 1):
        if frozen_encoder and epoch == int(args.frozen_epochs) + 1:
            set_encoder_trainable(model, True)
            optimizer = build_optimizer(
                args, model, base_lr=float(args.lr) * float(args.unfrozen_lr_factor)
            )
            scheduler = build_scheduler(args, optimizer)
            print("Encoder descongelado")

        lr_before = current_lr(optimizer)
        train_loss = _train_one_epoch(
            model=model,
            loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            grad_clip=float(args.grad_clip),
            amp_enabled=amp_enabled,
            scaler=scaler,
        )
        val_metrics = _validate(
            model=model,
            loader=val_loader,
            loss_fn=loss_fn,
            device=device,
            threshold=float(args.threshold),
            amp_enabled=amp_enabled,
            threshold_grid=args.threshold_grid if args.tune_threshold else None,
        )
        monitor_value = val_metrics[args.early_stopping_monitor]
        f2_value = float(
            val_metrics["val_f2_tuned"] if args.tune_threshold else val_metrics["val_f2"]
        )
        f2_eligible = epoch >= args.min_epoch_for_f2_selection

        if scheduler is not None and f2_eligible and epoch >= int(args.min_epochs_before_stop):
            scheduler.step(monitor_value)

        lr_after = current_lr(optimizer)
        lr_reduced = lr_after < lr_before

        row = {
            "epoch": epoch,
            "lr": lr_after,
            "encoder_lr": next(
                (
                    float(group["lr"])
                    for group in optimizer.param_groups
                    if group.get("name") == "encoder"
                ),
                0.0,
            ),
            "loss_name": args.loss,
            "tversky_alpha": args.tversky_alpha,
            "tversky_beta": args.tversky_beta,
            "tversky_gamma": args.tversky_gamma,
            "train_loss": train_loss,
            **val_metrics,
            "best_val_iou": max(best_val_iou, val_metrics["val_iou"]),
            "best_val_f2": max(best_f2, f2_value) if f2_eligible else None,
            "f2_selection_eligible": f2_eligible,
            "no_improve_epochs": no_improve_epochs,
        }
        _append_history(history_path, row)

        print(
            f"Epoch {epoch:03d} | lr={lr_after:.2e} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"val_dice={val_metrics['val_dice']:.4f} | "
            f"val_iou={val_metrics['val_iou']:.4f} | "
            f"val_recall={val_metrics['val_recall']:.4f} | "
            f"val_fnr={val_metrics['val_fnr']:.4f} | "
            f"val_f2={val_metrics['val_f2']:.4f}"
        )
        if args.tune_threshold:
            print(
                f"  F2 tuned={f2_value:.4f} | threshold={val_metrics['val_f2_threshold']:.2f} | "
                f"recall={val_metrics['val_tuned_recall']:.4f} | precision={val_metrics['val_tuned_precision']:.4f}"
            )
        if lr_reduced:
            print(f"  -> LR reducido: {lr_before:.2e} -> {lr_after:.2e}")

        improved_iou = val_metrics["val_iou"] > best_val_iou + args.early_stopping_min_delta
        improved_f2 = f2_eligible and f2_value > best_f2 + args.early_stopping_min_delta
        if improved_iou:
            best_val_iou = float(val_metrics["val_iou"])
        if improved_f2:
            best_f2 = f2_value

        def save(path, threshold=None):
            _save_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                spec=spec,
                args=args,
                epoch=epoch,
                best_val_iou=best_val_iou,
                metrics=val_metrics,
                decision_threshold=threshold,
            )

        if args.save_checkpoints and improved_f2:
            threshold = float(val_metrics.get("val_f2_threshold", args.threshold))
            save(best_f2_path, threshold if args.tune_threshold else None)
            selection = {
                "checkpoint": best_f2_path.name,
                "epoch": epoch,
                "f2": best_f2,
                "threshold": threshold,
                "threshold_grid": args.threshold_grid if args.tune_threshold else [args.threshold],
                "min_epoch_for_f2_selection": args.min_epoch_for_f2_selection,
                "metrics": val_metrics,
            }
            (args.output_dir / "selection_f2.json").write_text(
                json.dumps(selection, indent=2), encoding="utf-8"
            )
        if args.save_checkpoints and args.checkpoint_policy == "comparison" and improved_iou:
            save(best_path)

        if not f2_eligible:
            no_improve_epochs = 0
        elif monitor_value > best_monitor_score + args.early_stopping_min_delta:
            best_monitor_score = monitor_value
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if (
            int(args.early_stopping_patience) > 0
            and f2_eligible
            and epoch >= int(args.min_epochs_before_stop)
            and no_improve_epochs >= int(args.early_stopping_patience)
        ):
            print(
                "Early stopping activado: "
                f"{no_improve_epochs} epocas sin mejora en {args.early_stopping_monitor}."
            )
            break

    return 0
