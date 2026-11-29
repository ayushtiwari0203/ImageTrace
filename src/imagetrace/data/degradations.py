"""Reproducible, seeded image degradation generators."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

_INTERPOLATION_MAP: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}


@dataclass(frozen=True)
class DegradationResult:
    """Output of a deterministic degradation transformation."""

    image_rgb: np.ndarray
    transformation: str
    parameters: dict[str, Any]
    seed: int


def _validate_rgb_uint8(image_rgb: np.ndarray) -> np.ndarray:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got {image_rgb.shape}.")
    if image_rgb.dtype != np.uint8:
        return np.clip(np.rint(image_rgb), 0, 255).astype(np.uint8)
    return image_rgb.copy()


def _jpeg_roundtrip(image_rgb: np.ndarray, quality: int) -> np.ndarray:
    if not (1 <= quality <= 100):
        raise ValueError(f"JPEG quality must be in [1, 100], got {quality}.")
    buffer = io.BytesIO()
    Image.fromarray(image_rgb, mode="RGB").save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert("RGB"), dtype=np.uint8).copy()


def apply_jpeg_compression(
    image_rgb: np.ndarray,
    quality: int = 50,
    seed: int = 42,
) -> DegradationResult:
    """Simulate JPEG compression loss at a specified quality factor."""
    src = _validate_rgb_uint8(image_rgb)
    out = _jpeg_roundtrip(src, quality=quality)
    return DegradationResult(
        image_rgb=out,
        transformation="jpeg_compression",
        parameters={"quality": int(quality)},
        seed=seed,
    )


def apply_resize_roundtrip(
    image_rgb: np.ndarray,
    scale: float = 0.5,
    interpolation: str = "bicubic",
    restore_size: bool = True,
    seed: int = 42,
) -> DegradationResult:
    """Downscale (or rescale) an image and optionally restore original dimensions."""
    src = _validate_rgb_uint8(image_rgb)
    if scale <= 0.0 or scale > 4.0:
        raise ValueError(f"Scale must be in (0, 4.0], got {scale}.")
    interp_key = interpolation.lower()
    if interp_key not in _INTERPOLATION_MAP:
        raise ValueError(f"Unsupported interpolation '{interpolation}'.")

    orig_h, orig_w = src.shape[:2]
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    down_interp = cv2.INTER_AREA if scale < 1.0 and interp_key == "area" else _INTERPOLATION_MAP[interp_key]
    resized = cv2.resize(src, (new_w, new_h), interpolation=down_interp)

    if restore_size:
        out = cv2.resize(resized, (orig_w, orig_h), interpolation=_INTERPOLATION_MAP[interp_key])
    else:
        out = resized

    return DegradationResult(
        image_rgb=out,
        transformation="resize",
        parameters={
            "scale": float(scale),
            "interpolation": interp_key,
            "restore_size": bool(restore_size),
            "intermediate_size": [new_w, new_h],
        },
        seed=seed,
    )


def apply_crop(
    image_rgb: np.ndarray,
    fraction: float = 0.8,
    seed: int = 42,
    mode: str = "seeded",
) -> DegradationResult:
    """Extract a deterministic center or seeded random crop."""
    src = _validate_rgb_uint8(image_rgb)
    if not (0.1 <= fraction <= 1.0):
        raise ValueError(f"Crop fraction must be in [0.1, 1.0], got {fraction}.")

    h, w = src.shape[:2]
    crop_h = max(1, int(round(h * fraction)))
    crop_w = max(1, int(round(w * fraction)))

    if mode == "center":
        y0 = (h - crop_h) // 2
        x0 = (w - crop_w) // 2
    elif mode == "seeded":
        rng = np.random.default_rng(seed)
        y0 = int(rng.integers(0, h - crop_h + 1))
        x0 = int(rng.integers(0, w - crop_w + 1))
    else:
        raise ValueError(f"Unsupported crop mode '{mode}'. Use 'seeded' or 'center'.")

    cropped = src[y0 : y0 + crop_h, x0 : x0 + crop_w].copy()
    return DegradationResult(
        image_rgb=cropped,
        transformation="crop",
        parameters={
            "fraction": float(fraction),
            "mode": mode,
            "x": x0,
            "y": y0,
            "crop_width": crop_w,
            "crop_height": crop_h,
        },
        seed=seed,
    )


def apply_gaussian_blur(
    image_rgb: np.ndarray,
    sigma: float = 1.5,
    kernel_size: int | None = None,
    seed: int = 42,
) -> DegradationResult:
    """Apply deterministic Gaussian blur."""
    src = _validate_rgb_uint8(image_rgb)
    if sigma <= 0.0:
        raise ValueError(f"Gaussian blur sigma must be > 0, got {sigma}.")
    if kernel_size is None:
        k = max(3, int(2 * round(3 * sigma) + 1))
    else:
        k = int(kernel_size)
        if k < 3 or k % 2 == 0:
            raise ValueError(f"kernel_size must be an odd integer >= 3, got {k}.")

    blurred = cv2.GaussianBlur(src, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))
    return DegradationResult(
        image_rgb=blurred,
        transformation="gaussian_blur",
        parameters={"sigma": float(sigma), "kernel_size": k},
        seed=seed,
    )


def apply_gaussian_noise(
    image_rgb: np.ndarray,
    sigma: float = 15.0,
    seed: int = 42,
) -> DegradationResult:
    """Add reproducible zero-mean Gaussian noise (sigma on [0, 255] scale)."""
    src = _validate_rgb_uint8(image_rgb)
    if sigma < 0.0:
        raise ValueError(f"Noise sigma must be >= 0, got {sigma}.")
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=src.shape).astype(np.float32)
    noisy = np.clip(src.astype(np.float32) + noise, 0.0, 255.0)
    return DegradationResult(
        image_rgb=np.rint(noisy).astype(np.uint8),
        transformation="gaussian_noise",
        parameters={"sigma": float(sigma)},
        seed=seed,
    )


def apply_repeated_reencoding(
    image_rgb: np.ndarray,
    qualities: Sequence[int] = (75, 50),
    seed: int = 42,
) -> DegradationResult:
    """Apply multiple sequential JPEG re-encoding passes."""
    if not qualities:
        raise ValueError("qualities must contain at least one JPEG quality integer.")
    current = _validate_rgb_uint8(image_rgb)
    schedule = [int(q) for q in qualities]
    for quality in schedule:
        current = _jpeg_roundtrip(current, quality=quality)

    return DegradationResult(
        image_rgb=current,
        transformation="repeated_reencoding",
        parameters={"qualities": schedule, "passes": len(schedule)},
        seed=seed,
    )


_STEP_REGISTRY: dict[str, Callable[..., DegradationResult]] = {
    "jpeg_compression": apply_jpeg_compression,
    "resize": apply_resize_roundtrip,
    "crop": apply_crop,
    "gaussian_blur": apply_gaussian_blur,
    "gaussian_noise": apply_gaussian_noise,
    "repeated_reencoding": apply_repeated_reencoding,
}


def apply_combined_degradations(
    image_rgb: np.ndarray,
    steps: Sequence[Mapping[str, Any]],
    seed: int = 42,
) -> DegradationResult:
    """Apply a sequence of named degradation steps deterministically."""
    if not steps:
        raise ValueError("steps must contain at least one transformation step.")

    current = _validate_rgb_uint8(image_rgb)
    recorded_steps: list[dict[str, Any]] = []

    for idx, step in enumerate(steps):
        name = str(step.get("name", ""))
        if name not in _STEP_REGISTRY:
            raise ValueError(f"Unknown degradation step '{name}'.")
        params = dict(step.get("params", {}))
        step_seed = seed + idx
        result = _STEP_REGISTRY[name](current, seed=step_seed, **params)
        current = result.image_rgb
        recorded_steps.append(
            {
                "name": result.transformation,
                "parameters": result.parameters,
                "seed": step_seed,
            }
        )

    return DegradationResult(
        image_rgb=current,
        transformation="combined",
        parameters={"steps": recorded_steps},
        seed=seed,
    )


FORWARDED_PRESETS: dict[str, list[dict[str, Any]]] = {
    "messaging_standard": [
        {"name": "resize", "params": {"scale": 0.75, "interpolation": "bicubic", "restore_size": False}},
        {"name": "jpeg_compression", "params": {"quality": 70}},
    ],
    "social_recompress": [
        {"name": "resize", "params": {"scale": 0.5, "interpolation": "bicubic", "restore_size": True}},
        {"name": "repeated_reencoding", "params": {"qualities": [75, 50]}},
    ],
    "screenshot_crop_blur": [
        {"name": "crop", "params": {"fraction": 0.85, "mode": "center"}},
        {"name": "gaussian_blur", "params": {"sigma": 1.0}},
        {"name": "jpeg_compression", "params": {"quality": 65}},
    ],
    "noisy_low_res": [
        {"name": "gaussian_noise", "params": {"sigma": 10.0}},
        {"name": "resize", "params": {"scale": 0.5, "interpolation": "bilinear", "restore_size": True}},
        {"name": "jpeg_compression", "params": {"quality": 55}},
    ],
}


class ForwardedImageSimulator:
    """Deterministic simulator for social/messaging image forwarding pipelines."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)

    @staticmethod
    def available_presets() -> list[str]:
        """Return sorted names of built-in forwarding simulation presets."""
        return sorted(FORWARDED_PRESETS.keys())

    def simulate(
        self,
        image_rgb: np.ndarray,
        preset: str = "messaging_standard",
        custom_steps: Sequence[Mapping[str, Any]] | None = None,
        seed: int | None = None,
    ) -> DegradationResult:
        """Apply either a named forwarding preset or custom sequential pipeline."""
        use_seed = self.seed if seed is None else int(seed)
        if custom_steps is not None:
            result = apply_combined_degradations(image_rgb, steps=custom_steps, seed=use_seed)
            return DegradationResult(
                image_rgb=result.image_rgb,
                transformation="forwarded_custom",
                parameters=result.parameters,
                seed=use_seed,
            )

        if preset not in FORWARDED_PRESETS:
            raise ValueError(
                f"Unknown forwarding preset '{preset}'. Available: {self.available_presets()}"
            )
        result = apply_combined_degradations(image_rgb, steps=FORWARDED_PRESETS[preset], seed=use_seed)
        return DegradationResult(
            image_rgb=result.image_rgb,
            transformation=f"forwarded_{preset}",
            parameters={"preset": preset, **result.parameters},
            seed=use_seed,
        )


def save_derived_image(
    image_rgb: np.ndarray,
    output_path: Path,
    fmt: str = "PNG",
    quality: int = 95,
) -> Path:
    """Persist a derived RGB image to disk without modifying any source asset."""
    arr = _validate_rgb_uint8(image_rgb)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fmt_upper = fmt.upper()
    save_kwargs: dict[str, Any] = {}
    if fmt_upper in {"JPEG", "JPG", "WEBP"}:
        save_kwargs["quality"] = int(quality)
    Image.fromarray(arr, mode="RGB").save(dest, format="JPEG" if fmt_upper == "JPG" else fmt_upper, **save_kwargs)
    return dest
