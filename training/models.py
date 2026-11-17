"""Architectures used in the paper."""

from pathlib import Path
from .common.torch_models import ModelSpec

MODELS = {
    "unet_simple": ModelSpec(
        name="unet_simple",
        architecture="simple_unet",
        encoder_name=None,
        encoder_weights=None,
        freeze_encoder_epochs=0,
        default_output_dir=Path("outputs/unet_simple"),
    ),
    "resunet_resnet50": ModelSpec(
        name="resunet_resnet50",
        architecture="unet",
        encoder_name="resnet50",
        encoder_weights="imagenet",
        freeze_encoder_epochs=10,
        default_output_dir=Path("outputs/resunet_resnet50"),
    ),
    "unetpp_resnet50": ModelSpec(
        name="unetpp_resnet50",
        architecture="unetplusplus",
        encoder_name="resnet50",
        encoder_weights="imagenet",
        freeze_encoder_epochs=10,
        default_output_dir=Path("outputs/unetpp_resnet50"),
    ),
    "deeplabv3plus_resnet34": ModelSpec(
        name="deeplabv3plus_resnet34",
        architecture="deeplabv3plus",
        encoder_name="resnet34",
        encoder_weights="imagenet",
        freeze_encoder_epochs=10,
        default_output_dir=Path("outputs/deeplabv3plus_resnet34"),
    ),
    "deeplabv3plus_resnet50": ModelSpec(
        name="deeplabv3plus_resnet50",
        architecture="deeplabv3plus",
        encoder_name="resnet50",
        encoder_weights="imagenet",
        freeze_encoder_epochs=10,
        default_output_dir=Path("outputs/deeplabv3plus_resnet50"),
    ),
    "segformer_b2": ModelSpec(
        name="segformer_b2",
        architecture="segformer",
        encoder_name="mit_b2",
        encoder_weights="imagenet",
        freeze_encoder_epochs=10,
        default_output_dir=Path("outputs/segformer_b2"),
        decoder_segmentation_channels=256,
    ),
}


def get_model(name):
    return MODELS[name]
