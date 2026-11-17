"""Fresh-weight refit using the frozen duration and learning-rate schedule."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import math
import shutil
import subprocess
import sys
from training import comparison as cv

MODEL = "deeplabv3plus_resnet34"
SEED = 2048
LOCK = "final_selection_lock.json"
TRAIN_KEYS = (
    "mask_threshold",
    "batch_size",
    "frozen_epochs",
    "lr",
    "weight_decay",
    "encoder_lr_factor",
    "unfrozen_lr_factor",
    "encoder_weights",
    "amp",
    "grad_clip",
    "loss",
    "tversky_alpha",
    "tversky_beta",
    "tversky_gamma",
    "bce_weight",
    "tversky_weight",
    "augment",
    "aug_hflip_p",
    "aug_vflip_p",
    "aug_rotate_p",
    "aug_rotate_deg",
    "aug_brightness_contrast_p",
    "aug_brightness",
    "aug_contrast",
    "aug_noise_p",
    "aug_noise_std",
    "aug_blur_p",
)


def configuration(source, epochs):
    result = {key: source[key] for key in TRAIN_KEYS}
    result.update(
        seed=SEED,
        epochs=epochs,
        threshold=0.5,
        tune_threshold=False,
        early_stopping_patience=0,
        early_stopping_monitor="val_f2",
        lr_scheduler="none",
        val_split=None,
        checkpoint_optimizer_state=False,
    )
    return result


def train_locked(root, output, lock, lock_path):
    """Refit a previously verified lock; callers own protocol validation."""
    root, output, lock_path = (
        Path(root).resolve(),
        Path(output).resolve(),
        Path(lock_path).resolve(),
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite an existing run")
    import torch
    from training.common import torch_training as training
    from training.common.data import pair_image_mask_paths
    from training.common.torch_models import build_model, set_encoder_trainable
    from training.models import get_model

    SPEC = get_model("deeplabv3plus_resnet34")
    args = training.build_parser(SPEC).parse_args([])
    vars(args).update(lock["training_config"])
    seed = lock["seed"]
    if args.seed != seed:
        raise ValueError("Seed differs from frozen selection")
    if args.epochs != lock["epochs"] or len(lock["lr_plan"]) != args.epochs:
        raise ValueError("Duration and learning-rate plan differ")
    args.train_image_dir = root / "train/Imagenes"
    args.train_mask_dir = root / "train/Mascaras"
    args.val_image_dir = args.val_mask_dir = None
    args.output_dir = output
    training.validate_train_args(args)
    training.set_seed(seed)
    device = training.select_device(None)
    output.mkdir(parents=True, exist_ok=True)
    pairs = pair_image_mask_paths(args.train_image_dir, args.train_mask_dir)
    if len(pairs) != 130:
        raise ValueError("Expected all 130 train images")
    augmentation = {
        key.removeprefix("aug_"): value
        for key, value in vars(args).items()
        if key.startswith("aug_")
    }
    dataset = training.SegmentationDataset(
        pairs, mask_threshold=args.mask_threshold, augment=args.augment, aug_params=augmentation
    )
    loader = training._make_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    if len(loader) * args.batch_size != 130:
        raise ValueError("Every image must be included in each epoch")
    model = build_model(SPEC, encoder_weights=args.encoder_weights).to(device)
    frozen = set_encoder_trainable(model, False)
    if not frozen:
        raise ValueError("Expected an encoder to freeze")
    optimizer = training.build_optimizer(args, model, base_lr=lock["lr_plan"][0])
    loss_fn = training.build_loss(args)
    amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    digest = cv.sha256(lock_path)
    serial_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    spec = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(SPEC).items()}
    config = dict(
        stage=lock["stage"],
        model_spec=spec,
        args=serial_args,
        n_train=130,
        n_val=0,
        test_used=False,
        valid_pixels_only=True,
        images_per_epoch=130,
        batches_per_epoch=len(loader),
        selection_lock_sha256=digest,
        frozen_selection=lock,
        scheduler="fixed per-epoch LR; no validation feedback",
        stopping=f"{args.epochs} fixed epochs; last epoch is the final model",
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        device=str(device),
        gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        cudnn_version=torch.backends.cudnn.version(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
    )
    cv.write_json(output / "config.json", config)
    shutil.copy2(lock_path, output / LOCK)
    with (output / "environment_requirements.txt").open("x", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    print(
        f"FINAL DeepLabV3+ R34: seed={seed} train=130 val=0 test=0 epochs={args.epochs} threshold=0.5",
        flush=True,
    )
    for epoch, base_lr in enumerate(lock["lr_plan"], 1):
        if frozen and epoch == args.frozen_epochs + 1:
            set_encoder_trainable(model, True)
            optimizer = training.build_optimizer(args, model, base_lr=base_lr)
            frozen = False
        for group in optimizer.param_groups:
            group["lr"] = base_lr * (
                args.encoder_lr_factor if group.get("name") == "encoder" else 1.0
            )
        loss = training._train_one_epoch(
            model=model,
            loader=loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            grad_clip=args.grad_clip,
            amp_enabled=amp,
            scaler=scaler,
        )
        if not math.isfinite(loss):
            raise ValueError("Nonfinite loss; final model not produced")
        training._append_history(
            output / "history.csv",
            dict(
                epoch=epoch,
                lr=base_lr,
                train_loss=loss,
                n_train=130,
                batches=len(loader),
                encoder_frozen=frozen,
            ),
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} lr={base_lr:.2e} train_loss={loss:.6f} encoder_frozen={frozen}",
            flush=True,
        )
    payload = dict(
        model_state=model.state_dict(),
        model_name=MODEL,
        architecture=SPEC.architecture,
        encoder_name=SPEC.encoder_name,
        encoder_weights=args.encoder_weights,
        in_channels=SPEC.in_channels,
        classes=SPEC.classes,
        decoder_segmentation_channels=SPEC.decoder_segmentation_channels,
        epoch=args.epochs,
        seed=seed,
        threshold=0.5,
        threshold_selection=lock["threshold_rule"],
        stage=lock["stage"],
        train_args=serial_args,
        valid_pixels_only=True,
        selection_lock_sha256=digest,
        test_used=False,
        metrics={},
        optimizer_state_saved=False,
        warning="Final train-all weights, not yet evaluated.",
    )
    checkpoint = output / f"final_{MODEL}.pth"
    temporary = checkpoint.with_suffix(".pth.tmp")
    torch.save(payload, temporary)
    temporary.replace(checkpoint)
    cv.write_json(
        output / "completion.json",
        dict(
            exit_code=0,
            model=MODEL,
            seed=seed,
            checkpoint=checkpoint.name,
            checkpoint_sha256=cv.sha256(checkpoint),
            selection_lock_sha256=digest,
            epochs=args.epochs,
            threshold=0.5,
            n_train=130,
            n_val=0,
            test_used=False,
        ),
    )
    return 0
