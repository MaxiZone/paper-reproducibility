"""Apply a trained DeepLab checkpoint to grayscale images at fixed threshold 0.5."""

from pathlib import Path
import argparse
import cv2
import torch
import torch.nn.functional as F
from training.common.data import DEFAULT_IMAGE_EXTENSIONS, load_gray_float01
from training.common.torch_models import ModelSpec, build_model
from training.common.torch_training import select_device


def infer(checkpoint, images, output, device=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new output directory")
    paths = sorted(
        p
        for p in Path(images).iterdir()
        if p.is_file() and p.suffix.lower() in DEFAULT_IMAGE_EXTENSIONS
    )
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Expected images with unique stems")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if payload["model_name"] != "deeplabv3plus_resnet34":
        raise ValueError("Expected DeepLabV3+ ResNet34")
    spec = ModelSpec(
        name=payload["model_name"],
        architecture=payload["architecture"],
        encoder_name=payload["encoder_name"],
        in_channels=payload["in_channels"],
        classes=payload["classes"],
    )
    device = select_device(device)
    model = build_model(spec, encoder_weights=None).to(device).eval()
    model.load_state_dict(payload["model_state"], strict=True)
    output.mkdir(parents=True)
    with torch.inference_mode():
        for path in paths:
            array = load_gray_float01(path)
            h, w = array.shape
            tensor = torch.from_numpy(array.copy())[None, None].to(device)
            tensor = F.pad(tensor, (0, -w % 32, 0, -h % 32))
            pred = torch.sigmoid(model(tensor).float())[0, 0, :h, :w].cpu().numpy() > 0.5
            if not cv2.imwrite(str(output / (path.stem + ".png")), pred.astype("uint8") * 255):
                raise OSError("Could not save predicted mask")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "images", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device")
    a = p.parse_args()
    infer(a.checkpoint, a.images, a.output, a.device)
