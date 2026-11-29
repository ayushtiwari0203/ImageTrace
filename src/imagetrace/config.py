"""Configuration models and environment metadata helpers."""

from __future__ import annotations

import os
import platform
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml
from pydantic import BaseModel, Field, model_validator


def get_project_root() -> Path:
    """Resolve the repository root dynamically without hardcoded filesystem paths."""
    env_root = os.getenv("IMAGETRACE_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def resolve_configured_dir(project_root: Path, env_var: str, default_relative: str) -> Path:
    """Resolve a storage/output directory from an environment variable or relative default."""
    raw = os.getenv(env_var)
    candidate = Path(raw).expanduser() if raw else Path(default_relative)
    if not candidate.is_absolute():
        return (project_root / candidate).resolve()
    return candidate.resolve()


class ValidationConfig(BaseModel):
    """Settings governing image signature, dimension, and size validation."""

    supported_formats: list[str] = Field(default_factory=lambda: ["JPEG", "PNG", "WEBP"])
    max_file_bytes: int = Field(default=20_971_520, gt=0)
    max_image_pixels: int = Field(default=25_000_000, gt=0)
    min_width: int = Field(default=64, ge=1)
    min_height: int = Field(default=64, ge=1)
    max_width: int = Field(default=8192, ge=1)
    max_height: int = Field(default=8192, ge=1)


class NormalizationConfig(BaseModel):
    """Settings governing color mode conversion and tensor/array normalization."""

    target_color_mode: str = "RGB"
    scale_to_unit: bool = True
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)


class DegradationConfig(BaseModel):
    """Parameters for reproducible image degradation pipelines."""

    jpeg_qualities: list[int] = Field(default_factory=lambda: [30, 50, 70, 90])
    resize_scales: list[float] = Field(default_factory=lambda: [0.5, 0.75])
    crop_fractions: list[float] = Field(default_factory=lambda: [0.75, 0.85])
    blur_sigmas: list[float] = Field(default_factory=lambda: [0.8, 1.5, 2.5])
    noise_sigmas: list[float] = Field(default_factory=lambda: [5.0, 15.0, 25.0])
    reencode_schedules: list[list[int]] = Field(default_factory=lambda: [[75, 50], [85, 65, 45]])


class SplitConfig(BaseModel):
    """Ratios and grouping rules for source-level dataset splitting."""

    train_ratio: float = Field(default=0.70, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    group_by: str = "source_id"

    @model_validator(mode="after")
    def _validate_ratios(self) -> "SplitConfig":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class DataConfig(BaseModel):
    """Top-level configuration for Phase 1 dataset preparation."""

    seed: int = 42
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    degradations: DegradationConfig = Field(default_factory=DegradationConfig)
    splits: SplitConfig = Field(default_factory=SplitConfig)


def load_data_config(config_path: Path) -> DataConfig:
    """Load and validate a YAML data configuration file."""
    with Path(config_path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return DataConfig.model_validate(raw)


def set_global_seed(seed: int) -> None:
    """Set deterministic random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_runtime_environment() -> dict[str, Any]:
    """Capture runtime library and CUDA device versions for experiment reproducibility."""
    import cv2
    import PIL

    cuda_available = torch.cuda.is_available()
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_device": torch.cuda.get_device_name(0) if cuda_available else None,
        "opencv_version": cv2.__version__,
        "pillow_version": PIL.__version__,
        "numpy_version": np.__version__,
    }
