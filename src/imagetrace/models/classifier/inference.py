"""Inference wrapper for trained manipulation classification checkpoints."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

from imagetrace.evaluation.metrics_classifier import interpret_manipulation_probability
from imagetrace.models.classifier.network import ManipulationClassifierNet
from imagetrace.models.restoration.inference import select_device

CLASSIFIER_DISCLAIMER = (
    "Manipulation classification is a statistical model estimate, not legal proof or certainty of tampering."
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def preprocess_for_classifier(image_rgb: np.ndarray, input_size: int = 224) -> torch.Tensor:
    """Resize and ImageNet-normalize an RGB uint8 image into a (1, 3, H, W) tensor."""
    resized = cv2.resize(image_rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)
    arr = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


@dataclass(frozen=True)
class ClassificationPrediction:
    """Structured manipulation prediction output."""

    status: str
    predicted_class: Optional[str]
    probabilities: Optional[dict[str, float]]
    confidence: Optional[float]
    model_version: str
    device_used: str
    duration_ms: float
    warnings: list[str]
    disclaimer: str = CLASSIFIER_DISCLAIMER


class ClassifierPredictor:
    """Loads a trained ManipulationClassifierNet checkpoint and executes inference."""

    def __init__(
        self,
        checkpoint_path: Optional[Path],
        prefer_gpu: bool = True,
        inconclusive_low: float = 0.35,
        inconclusive_high: float = 0.65,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.device = select_device(prefer_gpu=prefer_gpu)
        self.inconclusive_low = inconclusive_low
        self.inconclusive_high = inconclusive_high
        self.input_size = 224
        self.model: Optional[ManipulationClassifierNet] = None
        self.model_version = "unavailable"
        self.load_error: Optional[str] = None

        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self._load_checkpoint(self.checkpoint_path)
        elif self.checkpoint_path is not None:
            self.load_error = f"Checkpoint file missing: {self.checkpoint_path}"

    def _load_checkpoint(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        arch = payload.get("arch_config", {})
        self.input_size = int(arch.get("input_size", 224))
        model = ManipulationClassifierNet(
            backbone=str(arch.get("backbone", "resnet18")),
            pretrained=False,
            dropout=float(arch.get("dropout", 0.3)),
            num_classes=int(arch.get("num_classes", 2)),
        )
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval().to(self.device)
        self.model = model
        self.model_version = str(payload.get("version", "1.0.0"))

    def predict(self, image_rgb: np.ndarray) -> ClassificationPrediction:
        """Predict authentic vs manipulated probabilities conservatively."""
        start = time.perf_counter()
        warnings: list[str] = [CLASSIFIER_DISCLAIMER]

        if self.model is None:
            warnings.append(self.load_error or "Model not trained yet.")
            return ClassificationPrediction(
                status="model_unavailable",
                predicted_class=None,
                probabilities=None,
                confidence=None,
                model_version=self.model_version,
                device_used="cpu",
                duration_ms=(time.perf_counter() - start) * 1000.0,
                warnings=warnings,
            )

        tensor = preprocess_for_classifier(image_rgb, input_size=self.input_size)
        device_used = str(self.device)
        try:
            with torch.no_grad():
                logits = self.model(tensor.to(self.device))
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device.type == "cuda":
                torch.cuda.empty_cache()
                self.device = torch.device("cpu")
                self.model = self.model.to(self.device)
                device_used = "cpu"
                warnings.append("CUDA OOM during classification inference; safely fell back to CPU.")
                with torch.no_grad():
                    logits = self.model(tensor.to(self.device))
                    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            else:
                raise

        prob_auth = round(float(probs[0]), 6)
        prob_manip = round(float(probs[1]), 6)
        label, confidence = interpret_manipulation_probability(
            prob_manip,
            inconclusive_low=self.inconclusive_low,
            inconclusive_high=self.inconclusive_high,
        )
        if label == "inconclusive":
            warnings.append(
                f"Low confidence prediction (p_manipulated={prob_manip:.3f} within inconclusive band "
                f"[{self.inconclusive_low:.2f}, {self.inconclusive_high:.2f}])."
            )

        return ClassificationPrediction(
            status="completed",
            predicted_class=label,
            probabilities={"authentic": prob_auth, "manipulated": prob_manip},
            confidence=round(float(confidence), 6),
            model_version=self.model_version,
            device_used=device_used,
            duration_ms=(time.perf_counter() - start) * 1000.0,
            warnings=warnings,
        )
