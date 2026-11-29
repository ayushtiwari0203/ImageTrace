"""2x Super-resolution model package."""

from __future__ import annotations

from imagetrace.models.restoration.inference import (
    RESTORATION_DISCLAIMER,
    RestorationPrediction,
    RestorationPredictor,
    bicubic_upscale_2x,
)
from imagetrace.models.restoration.network import ResidualBlock, ResidualSRNet

__all__ = [
    "RESTORATION_DISCLAIMER",
    "ResidualBlock",
    "ResidualSRNet",
    "RestorationPrediction",
    "RestorationPredictor",
    "bicubic_upscale_2x",
]
