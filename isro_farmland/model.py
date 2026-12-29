"""A small U-Net, written out in full so every step can be followed."""

from __future__ import annotations

import torch
from torch import nn

from .config import BANDS, CLASS_NAMES


def double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two rounds of: look at a 3x3 neighbourhood, normalise, apply non-linearity."""
    layers = []
    for channels in (in_channels, out_channels):
        layers += [
            nn.Conv2d(channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """Label every pixel of a (batch, bands, height, width) image.

    The encoder halves the resolution three times to see wider context. The
    decoder restores it, and skip connections hand back the fine detail (field
    edges, canals) that downsampling blurred away. Height and width must be
    multiples of 8.
    """

    def __init__(self, in_channels: int = len(BANDS), classes: int = len(CLASS_NAMES), width: int = 32):
        super().__init__()
        w = width
        self.down1 = double_conv(in_channels, w)
        self.down2 = double_conv(w, 2 * w)
        self.down3 = double_conv(2 * w, 4 * w)
        self.bottom = double_conv(4 * w, 8 * w)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, stride=2)
        self.dec3 = double_conv(8 * w, 4 * w)
        self.up2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2)
        self.dec2 = double_conv(4 * w, 2 * w)
        self.up1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
        self.dec1 = double_conv(2 * w, w)
        self.head = nn.Conv2d(w, classes, 1)  # one score per class per pixel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        x = self.bottom(self.pool(d3))
        x = self.dec3(torch.cat([self.up3(x), d3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), d2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), d1], dim=1))
        return self.head(x)
