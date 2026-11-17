from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from torch import nn

from .simple_unet import SimpleUNet


@dataclass(frozen=True)
class ModelSpec:
    name: str
    architecture: str
    encoder_name: Optional[str] = None
    encoder_weights: Optional[str] = None
    in_channels: int = 1
    classes: int = 1
    freeze_encoder_epochs: int = 10
    default_output_dir: Path = Path("outputs/modelo")
    decoder_segmentation_channels: Optional[int] = None


def parse_optional_string(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).strip()
    if normalized.lower() in {"", "none", "null", "false"}:
        return None
    return normalized


def build_model(spec: ModelSpec, *, encoder_weights: Optional[str] = None) -> nn.Module:
    architecture = spec.architecture.lower()
    weights = parse_optional_string(encoder_weights)

    if architecture == "simple_unet":
        return SimpleUNet(in_channels=spec.in_channels, classes=spec.classes)

    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "segmentation_models_pytorch is required for this model. "
            "Install the dependencies from training/requirements_publication.txt "
            "in the training environment."
        ) from exc

    smp_classes = {
        "unet": "Unet",
        "unetplusplus": "UnetPlusPlus",
        "deeplabv3plus": "DeepLabV3Plus",
        "segformer": "Segformer",
    }

    try:
        class_name = smp_classes[architecture]
    except KeyError as exc:
        raise ValueError(f"Unsupported architecture: {spec.architecture!r}") from exc

    if not hasattr(smp, class_name):
        raise RuntimeError(
            f"The installed segmentation_models_pytorch does not expose {class_name}. "
            "Check the package version in the training environment."
        )

    model_cls = getattr(smp, class_name)
    if spec.encoder_name is None:
        raise ValueError(f"encoder_name is required for architecture {architecture}.")

    model_kwargs = {}
    if spec.decoder_segmentation_channels is not None:
        if architecture != "segformer":
            raise ValueError("decoder_segmentation_channels is only supported for SegFormer.")
        if spec.decoder_segmentation_channels <= 0:
            raise ValueError("decoder_segmentation_channels must be positive.")
        model_kwargs["decoder_segmentation_channels"] = spec.decoder_segmentation_channels

    return model_cls(
        encoder_name=spec.encoder_name,
        encoder_weights=weights,
        in_channels=spec.in_channels,
        classes=spec.classes,
        activation=None,
        **model_kwargs,
    )


def set_encoder_trainable(model: nn.Module, trainable: bool) -> bool:
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return False

    for parameter in encoder.parameters():
        parameter.requires_grad = trainable
    return True
