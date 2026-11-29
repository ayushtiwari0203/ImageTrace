"""Lightweight Residual CNN for 2x super-resolution on 4GB VRAM GPUs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Compact residual block with scaled skip connection for training stability."""

    def __init__(self, channels: int, res_scale: float = 0.2) -> None:
        super().__init__()
        self.res_scale = res_scale
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class ResidualSRNet(nn.Module):
    """2x Super-Resolution CNN predicting high-frequency residuals over bicubic upsampling."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 48,
        num_residual_blocks: int = 8,
        scale_factor: int = 2,
    ) -> None:
        super().__init__()
        if scale_factor != 2:
            raise ValueError(f"ResidualSRNet currently supports scale_factor=2, got {scale_factor}.")
        self.scale_factor = scale_factor
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_residual_blocks = num_residual_blocks

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.PReLU(num_parameters=base_channels),
        )
        self.trunk = nn.Sequential(
            *[ResidualBlock(base_channels) for _ in range(num_residual_blocks)],
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * (scale_factor**2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.PReLU(num_parameters=base_channels),
            nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, lr: torch.Tensor) -> torch.Tensor:
        """Predict 2x super-resolved RGB tensor clamped to [0, 1] during eval."""
        base = F.interpolate(lr, scale_factor=self.scale_factor, mode="bicubic", align_corners=False)
        feat = self.head(lr)
        feat = feat + self.trunk(feat)
        residual = self.upsample(feat)
        out = base + residual
        if not self.training:
            out = torch.clamp(out, 0.0, 1.0)
        return out
