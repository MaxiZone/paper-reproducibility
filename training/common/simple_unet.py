from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleUNet(nn.Module):
    """A small vanilla U-Net for binary masks."""

    def __init__(
        self,
        *,
        in_channels: int = 1,
        classes: int = 1,
        features: tuple[int, ...] = (32, 64, 128, 256),
    ) -> None:
        super().__init__()

        self.down_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        current_channels = in_channels
        for feature_channels in features:
            self.down_blocks.append(DoubleConv(current_channels, feature_channels))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            current_channels = feature_channels

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.up_transpose = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        current_channels = features[-1] * 2
        for feature_channels in reversed(features):
            self.up_transpose.append(
                nn.ConvTranspose2d(
                    current_channels,
                    feature_channels,
                    kernel_size=2,
                    stride=2,
                )
            )
            self.up_blocks.append(DoubleConv(feature_channels * 2, feature_channels))
            current_channels = feature_channels

        self.final_conv = nn.Conv2d(features[0], classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        for block, pool in zip(self.down_blocks, self.pools):
            x = block(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)
        skips = list(reversed(skips))

        for idx, (up, block) in enumerate(zip(self.up_transpose, self.up_blocks)):
            x = up(x)
            skip = skips[idx]
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(
                    x,
                    size=skip.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            x = torch.cat([skip, x], dim=1)
            x = block(x)

        return self.final_conv(x)
