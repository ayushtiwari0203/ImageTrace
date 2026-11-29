"""Safe image validation, signature verification, decoding, normalization, and source hashing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from imagetrace.config import ValidationConfig

_FORMAT_ALIASES: dict[str, str] = {
    "JPG": "JPEG",
    "JPEG": "JPEG",
    "JFIF": "JPEG",
    "MPO": "JPEG",
    "PNG": "PNG",
    "WEBP": "WEBP",
}

ALLOWED_UPLOAD_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
ALLOWED_UPLOAD_MIME_TYPES: frozenset[str] = frozenset(
    {"image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/webp"}
)
FORMAT_TO_MIME: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


def normalize_upload_extension(filename: str) -> str:
    """Return lowercase file suffix (e.g., '.jpg', '.jpeg') and validate if present."""
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ImageValidationError(
            "unsupported_extension",
            f"Unsupported file extension '{ext}'. Supported extensions: .jpg, .jpeg, .png, .webp.",
        )
    return ext


def normalize_mime_type(detected_format: str) -> str:
    """Map canonical detected image format ('JPEG', 'PNG', 'WEBP') to standard MIME type."""
    canonical = _FORMAT_ALIASES.get(detected_format.upper(), detected_format.upper())
    return FORMAT_TO_MIME.get(canonical, "application/octet-stream")


class ImageValidationError(ValueError):
    """Raised when an input file fails signature, size, pixel, or decoding checks."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ValidatedImage:
    """Immutable container holding validated image metadata and decoded RGB pixels."""

    source_id: str
    sha256: str
    detected_format: str
    mime_type: str
    width: int
    height: int
    file_size_bytes: int
    exif_transposed: bool
    image_rgb: np.ndarray


def detect_image_signature(header: bytes) -> Optional[str]:
    """Identify image format from magic bytes rather than filename extension."""
    if len(header) >= 3 and header[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if len(header) >= 8 and header[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "WEBP"
    return None


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest without modifying the source file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _check_dimensions(width: int, height: int, config: ValidationConfig) -> None:
    if width < config.min_width or height < config.min_height:
        raise ImageValidationError(
            "invalid_dimensions",
            f"Image dimensions {width}x{height} are below minimum "
            f"{config.min_width}x{config.min_height}.",
        )
    if width > config.max_width or height > config.max_height:
        raise ImageValidationError(
            "invalid_dimensions",
            f"Image dimensions {width}x{height} exceed maximum "
            f"{config.max_width}x{config.max_height}.",
        )
    if width * height > config.max_image_pixels:
        raise ImageValidationError(
            "decompression_bomb",
            f"Image pixel count {width * height} exceeds limit {config.max_image_pixels}.",
        )


def validate_and_decode_image(
    path: Path,
    config: Optional[ValidationConfig] = None,
) -> ValidatedImage:
    """Validate signature, size, pixel bounds, and decode safely to RGB uint8 ndarray."""
    cfg = config or ValidationConfig()
    target = Path(path)

    if not target.is_file():
        raise ImageValidationError("file_not_found", f"Image file does not exist: {target.name}")

    file_size = target.stat().st_size
    if file_size == 0:
        raise ImageValidationError("empty_file", f"Image file is empty: {target.name}")
    if file_size > cfg.max_file_bytes:
        raise ImageValidationError(
            "file_too_large",
            f"File size {file_size} bytes exceeds max_file_bytes={cfg.max_file_bytes}.",
        )

    with target.open("rb") as handle:
        header = handle.read(32)
    detected_format = detect_image_signature(header)
    allowed_formats = {_FORMAT_ALIASES.get(fmt.upper(), fmt.upper()) for fmt in cfg.supported_formats}
    if detected_format is None or detected_format not in allowed_formats:
        raise ImageValidationError(
            "unsupported_signature",
            f"Unsupported or unrecognized image signature for {target.name}.",
        )

    sha256 = compute_file_sha256(target)
    source_id = f"src_{sha256[:16]}"

    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = cfg.max_image_pixels
    try:
        with Image.open(target) as img:
            pil_format = (img.format or "").upper()
            if _FORMAT_ALIASES.get(pil_format, pil_format) != detected_format:
                raise ImageValidationError(
                    "corrupt_image",
                    f"Container format mismatch: signature={detected_format}, decoded={pil_format}.",
                )
            width, height = img.size
            _check_dimensions(width, height, cfg)

            # Force full decode to catch truncated or malformed bitstreams.
            img.load()
            orientation_tag = img.getexif().get(274, 1)
            transposed = ImageOps.exif_transpose(img)
            exif_transposed = orientation_tag != 1
            final_w, final_h = transposed.size
            _check_dimensions(final_w, final_h, cfg)

            rgb_img = transposed.convert("RGB")
            array = np.asarray(rgb_img, dtype=np.uint8).copy()
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("decompression_bomb", str(exc)) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("corrupt_image", f"Failed to decode image: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit

    return ValidatedImage(
        source_id=source_id,
        sha256=sha256,
        detected_format=detected_format,
        mime_type=normalize_mime_type(detected_format),
        width=int(array.shape[1]),
        height=int(array.shape[0]),
        file_size_bytes=file_size,
        exif_transposed=exif_transposed,
        image_rgb=array,
    )


def normalize_image(
    image_rgb: np.ndarray,
    scale_to_unit: bool = True,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Convert an RGB HxWx3 image array to finite float32 with optional standardization."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {image_rgb.shape}.")

    arr = image_rgb.astype(np.float32, copy=True)
    if scale_to_unit:
        arr /= 255.0

    if mean is not None or std is not None:
        if mean is None or std is None or len(mean) != 3 or len(std) != 3:
            raise ValueError("Both mean and std must be 3-element sequences when provided.")
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        if np.any(std_arr <= 0):
            raise ValueError("All std values must be strictly positive.")
        arr = (arr - mean_arr) / std_arr

    if not np.all(np.isfinite(arr)):
        raise ValueError("Normalized image contains non-finite values.")
    return arr


def denormalize_image(
    image_float: np.ndarray,
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
    from_unit: bool = True,
) -> np.ndarray:
    """Invert normalize_image back to clipped uint8 RGB."""
    if image_float.ndim != 3 or image_float.shape[2] != 3:
        raise ValueError(f"Expected RGB float image of shape (H, W, 3), got {image_float.shape}.")

    arr = image_float.astype(np.float32, copy=True)
    if mean is not None or std is not None:
        if mean is None or std is None or len(mean) != 3 or len(std) != 3:
            raise ValueError("Both mean and std must be 3-element sequences when provided.")
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        arr = arr * std_arr + mean_arr

    if from_unit:
        arr *= 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)
