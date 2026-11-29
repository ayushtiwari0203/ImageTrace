"""Bicubic baseline and VRAM-safe tiled inference for 2x Super-Resolution."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

from imagetrace.models.restoration.network import ResidualSRNet

RESTORATION_DISCLAIMER = (
    "Restoration is an AI-estimated 2x super-resolution output. "
    "Synthesized fine details are plausible estimates and are not guaranteed to match true original pixels."
)


def bicubic_upscale_2x(lr_rgb: np.ndarray) -> np.ndarray:
    """Deterministic 2x bicubic interpolation baseline."""
    h, w = lr_rgb.shape[:2]
    return cv2.resize(lr_rgb, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)


@dataclass(frozen=True)
class RestorationPrediction:
    """Outputs and metadata from running bicubic + CNN restoration."""

    bicubic_rgb: np.ndarray
    cnn_rgb: Optional[np.ndarray]
    model_version: str
    device_used: str
    duration_ms: float
    warnings: list[str]
    disclaimer: str = RESTORATION_DISCLAIMER


def select_device(prefer_gpu: bool = True) -> torch.device:
    """Choose CUDA when requested and available, otherwise CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class RestorationPredictor:
    """Loads a real ResidualSRNet checkpoint and runs tiled 2x super-resolution."""

    def __init__(
        self,
        checkpoint_path: Optional[Path],
        prefer_gpu: bool = True,
        tile_size: int = 256,
        tile_overlap: int = 16,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.device = select_device(prefer_gpu=prefer_gpu)
        self.tile_size = int(tile_size)
        self.tile_overlap = int(tile_overlap)
        self.model: Optional[ResidualSRNet] = None
        self.model_version = "bicubic_only"
        self.load_error: Optional[str] = None

        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self._load_checkpoint(self.checkpoint_path)
        elif self.checkpoint_path is not None:
            self.load_error = f"Checkpoint file missing: {self.checkpoint_path}"

    def _load_checkpoint(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        arch = payload.get("arch_config", {})
        model = ResidualSRNet(
            in_channels=int(arch.get("in_channels", 3)),
            base_channels=int(arch.get("base_channels", 48)),
            num_residual_blocks=int(arch.get("num_residual_blocks", 8)),
            scale_factor=int(arch.get("scale_factor", 2)),
        )
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval().to(self.device)
        self.model = model
        self.model_version = str(payload.get("version", "0.1.0"))

    def _infer_tensor_tiled(self, lr_rgb: np.ndarray) -> np.ndarray:
        assert self.model is not None
        h, w = lr_rgb.shape[:2]
        scale = self.model.scale_factor
        out_h, out_w = h * scale, w * scale

        # Fast path for small images
        if h <= self.tile_size and w <= self.tile_size:
            inp = torch.from_numpy(lr_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
            with torch.no_grad():
                pred = self.model(inp).squeeze(0).permute(1, 2, 0).cpu().numpy()
            return np.clip(np.rint(pred * 255.0), 0, 255).astype(np.uint8)

        # Tiled path with overlap blending to respect 4GB VRAM limits
        acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weights = np.zeros((out_h, out_w, 1), dtype=np.float32)
        stride = max(32, self.tile_size - self.tile_overlap)

        ys = sorted(set(list(range(0, max(1, h - self.tile_size + 1), stride)) + [max(0, h - self.tile_size)]))
        xs = sorted(set(list(range(0, max(1, w - self.tile_size + 1), stride)) + [max(0, w - self.tile_size)]))

        for y0 in ys:
            y1 = min(h, y0 + self.tile_size)
            for x0 in xs:
                x1 = min(w, x0 + self.tile_size)
                patch = lr_rgb[y0:y1, x0:x1]
                inp = torch.from_numpy(patch).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    sr_patch = self.model(inp).squeeze(0).permute(1, 2, 0).cpu().numpy()
                acc[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += sr_patch
                weights[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += 1.0

        blended = acc / np.maximum(weights, 1e-6)
        return np.clip(np.rint(blended * 255.0), 0, 255).astype(np.uint8)

    def predict(self, lr_rgb: np.ndarray) -> RestorationPrediction:
        """Run bicubic baseline and (if checkpoint loaded) CNN 2x restoration with CUDA OOM fallback."""
        start = time.perf_counter()
        warnings: list[str] = [RESTORATION_DISCLAIMER]
        bicubic = bicubic_upscale_2x(lr_rgb)

        if self.model is None:
            if self.load_error:
                warnings.append(self.load_error)
            else:
                warnings.append("CNN checkpoint not trained yet; returning deterministic bicubic baseline only.")
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RestorationPrediction(
                bicubic_rgb=bicubic,
                cnn_rgb=None,
                model_version="bicubic_baseline",
                device_used="cpu",
                duration_ms=elapsed_ms,
                warnings=warnings,
            )

        device_used = str(self.device)
        try:
            cnn_out = self._infer_tensor_tiled(lr_rgb)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device.type == "cuda":
                torch.cuda.empty_cache()
                self.device = torch.device("cpu")
                self.model = self.model.to(self.device)
                device_used = "cpu"
                warnings.append("CUDA OOM during tiled inference; safely fell back to CPU.")
                cnn_out = self._infer_tensor_tiled(lr_rgb)
            else:
                raise

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RestorationPrediction(
            bicubic_rgb=bicubic,
            cnn_rgb=cnn_out,
            model_version=self.model_version,
            device_used=device_used,
            duration_ms=elapsed_ms,
            warnings=warnings,
        )
