"""Inference and heatmap overlay generation for CompactUNet tampering localization."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

from imagetrace.models.classifier.inference import IMAGENET_MEAN, IMAGENET_STD
from imagetrace.models.localization.network import CompactUNet, ResNet18UNet
from imagetrace.models.restoration.inference import select_device

LOCALIZATION_DISCLAIMER = (
    "Highlighted regions indicate model-suspected manipulation probability only and are not proof of tampering."
)


def render_heatmap_overlay(
    image_rgb: np.ndarray,
    prob_map: np.ndarray,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Render standalone RGB heatmap and blended overlay over original RGB image."""
    h, w = image_rgb.shape[:2]
    if prob_map.shape[:2] != (h, w):
        prob_resized = cv2.resize(prob_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        prob_resized = prob_map.astype(np.float32)
    prob_uint8 = np.clip(np.rint(prob_resized * 255.0), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(prob_uint8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_rgb, 1.0 - alpha, heat_rgb, alpha, 0.0)
    return heat_rgb, overlay


@dataclass(frozen=True)
class LocalizationPrediction:
    """Pixel-level tampering localization output."""

    status: str
    prob_map: Optional[np.ndarray]
    heatmap_rgb: Optional[np.ndarray]
    overlay_rgb: Optional[np.ndarray]
    suspected_area_ratio: Optional[float]
    max_probability: Optional[float]
    model_version: str
    device_used: str
    duration_ms: float
    warnings: list[str]
    disclaimer: str = LOCALIZATION_DISCLAIMER


class LocalizationPredictor:
    """Loads a trained CompactUNet checkpoint and produces probability maps & overlays."""

    def __init__(
        self,
        checkpoint_path: Optional[Path],
        prefer_gpu: bool = True,
        threshold: float = 0.5,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.device = select_device(prefer_gpu=prefer_gpu)
        self.threshold = float(threshold)
        self.input_size = 256
        self.model: Optional[CompactUNet] = None
        self.model_version = "unavailable"
        self.load_error: Optional[str] = None

        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self._load_checkpoint(self.checkpoint_path)
        elif self.checkpoint_path is not None:
            self.load_error = f"Checkpoint file missing: {self.checkpoint_path}"

    def _load_checkpoint(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        arch = payload.get("arch_config", {})
        self.input_size = int(arch.get("input_size", 256))
        arch_name = str(arch.get("architecture", "compact_unet")).lower()
        if arch_name == "resnet18_unet":
            model: torch.nn.Module = ResNet18UNet(
                out_channels=int(arch.get("out_channels", 1)),
                pretrained=False,
            )
        else:
            model = CompactUNet(
                in_channels=int(arch.get("in_channels", 3)),
                out_channels=int(arch.get("out_channels", 1)),
                base_channels=int(arch.get("base_channels", 32)),
            )
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval().to(self.device)
        self.model = model
        self.model_version = str(payload.get("version", "1.0.0"))

    def predict(self, image_rgb: np.ndarray) -> LocalizationPrediction:
        """Predict pixel-level manipulation probability map and blended heatmap overlay."""
        start = time.perf_counter()
        warnings: list[str] = [LOCALIZATION_DISCLAIMER]

        if self.model is None:
            warnings.append(self.load_error or "Model not trained yet.")
            return LocalizationPrediction(
                status="model_unavailable",
                prob_map=None,
                heatmap_rgb=None,
                overlay_rgb=None,
                suspected_area_ratio=None,
                max_probability=None,
                model_version=self.model_version,
                device_used="cpu",
                duration_ms=(time.perf_counter() - start) * 1000.0,
                warnings=warnings,
            )

        orig_h, orig_w = image_rgb.shape[:2]
        resized = cv2.resize(image_rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        normed = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(normed).permute(2, 0, 1).unsqueeze(0)

        device_used = str(self.device)
        try:
            with torch.no_grad():
                logits = self.model(tensor.to(self.device))
                prob_small = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device.type == "cuda":
                torch.cuda.empty_cache()
                self.device = torch.device("cpu")
                self.model = self.model.to(self.device)
                device_used = "cpu"
                warnings.append("CUDA OOM during localization inference; safely fell back to CPU.")
                with torch.no_grad():
                    logits = self.model(tensor.to(self.device))
                    prob_small = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()
            else:
                raise

        prob_full = cv2.resize(prob_small.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        prob_full = np.clip(prob_full, 0.0, 1.0)
        heat_rgb, overlay_rgb = render_heatmap_overlay(image_rgb, prob_full)
        suspected_ratio = float(np.mean(prob_full >= self.threshold))
        max_prob = float(np.max(prob_full))

        return LocalizationPrediction(
            status="completed",
            prob_map=prob_full,
            heatmap_rgb=heat_rgb,
            overlay_rgb=overlay_rgb,
            suspected_area_ratio=round(suspected_ratio, 6),
            max_probability=round(max_prob, 6),
            model_version=self.model_version,
            device_used=device_used,
            duration_ms=(time.perf_counter() - start) * 1000.0,
            warnings=warnings,
        )
