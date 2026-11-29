"""Quantitative restoration evaluation metrics: PSNR, SSIM, and optional LPIPS."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_psnr(pred_rgb: np.ndarray, target_rgb: np.ndarray) -> float:
    """Compute PSNR (dB) on uint8 [0, 255] RGB images."""
    if pred_rgb.shape != target_rgb.shape:
        raise ValueError(f"Shape mismatch: pred={pred_rgb.shape}, target={target_rgb.shape}")
    return float(peak_signal_noise_ratio(target_rgb, pred_rgb, data_range=255))


def compute_ssim(pred_rgb: np.ndarray, target_rgb: np.ndarray) -> float:
    """Compute structural similarity (SSIM) on uint8 [0, 255] RGB images."""
    if pred_rgb.shape != target_rgb.shape:
        raise ValueError(f"Shape mismatch: pred={pred_rgb.shape}, target={target_rgb.shape}")
    return float(structural_similarity(target_rgb, pred_rgb, channel_axis=-1, data_range=255))


class LPIPSMeter:
    """Lazy-initialized LPIPS perceptual distance evaluator (lower is better)."""

    def __init__(self, net: str = "alex", device: str = "cpu") -> None:
        self.net = net
        self.device = device
        self._model: Optional[torch.nn.Module] = None

    def available(self) -> bool:
        try:
            import lpips  # noqa: F401
            return True
        except Exception:
            return False

    def compute(self, pred_rgb: np.ndarray, target_rgb: np.ndarray) -> Optional[float]:
        """Compute LPIPS distance if lpips package is available; otherwise None."""
        if not self.available():
            return None
        if self._model is None:
            import lpips

            self._model = lpips.LPIPS(net=self.net, verbose=False).to(self.device).eval()

        pred_t = (torch.from_numpy(pred_rgb).permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(0).to(self.device)
        targ_t = (torch.from_numpy(target_rgb).permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            dist = self._model(pred_t, targ_t)
        return float(dist.item())
