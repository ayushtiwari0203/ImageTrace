"""Unit tests for image validation, safe decoding, hashing, and normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from imagetrace.config import ValidationConfig
from imagetrace.data.validation import (
    ImageValidationError,
    compute_file_sha256,
    denormalize_image,
    detect_image_signature,
    normalize_image,
    validate_and_decode_image,
)


def _make_rgb_image(width: int = 128, height: int = 96) -> Image.Image:
    y, x = np.mgrid[0:height, 0:width]
    arr = np.stack(
        [
            (x * 2) % 256,
            (y * 3) % 256,
            ((x + y) * 2) % 256,
        ],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.mark.parametrize("fmt,ext", [("PNG", ".png"), ("JPEG", ".jpg"), ("WEBP", ".webp")])
def test_validate_supported_formats_and_immutability(tmp_path: Path, fmt: str, ext: str) -> None:
    img_path = tmp_path / f"sample{ext}"
    _make_rgb_image(128, 96).save(img_path, format=fmt)
    before_hash = compute_file_sha256(img_path)

    validated = validate_and_decode_image(img_path)

    assert validated.detected_format == fmt
    assert validated.width == 128
    assert validated.height == 96
    assert validated.image_rgb.shape == (96, 128, 3)
    assert validated.image_rgb.dtype == np.uint8
    assert validated.sha256 == before_hash
    assert validated.source_id == f"src_{before_hash[:16]}"
    assert compute_file_sha256(img_path) == before_hash


def test_exif_orientation_transpose(tmp_path: Path) -> None:
    img_path = tmp_path / "rotated.jpg"
    img = _make_rgb_image(120, 80)
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW -> expected upright dims 80x120
    img.save(img_path, format="JPEG", exif=exif)

    validated = validate_and_decode_image(img_path)
    assert validated.exif_transposed is True
    assert (validated.width, validated.height) == (80, 120)


def test_reject_spoofed_text_extension(tmp_path: Path) -> None:
    fake_jpg = tmp_path / "not_an_image.jpg"
    fake_jpg.write_text("this is definitely not a jpeg", encoding="utf-8")

    with pytest.raises(ImageValidationError) as exc:
        validate_and_decode_image(fake_jpg)
    assert exc.value.code == "unsupported_signature"


def test_reject_corrupt_truncated_jpeg(tmp_path: Path) -> None:
    good = tmp_path / "good.jpg"
    _make_rgb_image(128, 128).save(good, format="JPEG")
    raw = good.read_bytes()

    truncated = tmp_path / "truncated.jpg"
    truncated.write_bytes(raw[: max(20, len(raw) // 4)])

    with pytest.raises(ImageValidationError) as exc:
        validate_and_decode_image(truncated)
    assert exc.value.code == "corrupt_image"


def test_reject_empty_and_oversized_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ImageValidationError) as empty_exc:
        validate_and_decode_image(empty)
    assert empty_exc.value.code == "empty_file"

    valid = tmp_path / "valid.png"
    _make_rgb_image(128, 128).save(valid, format="PNG")
    tiny_limit_cfg = ValidationConfig(max_file_bytes=128)
    with pytest.raises(ImageValidationError) as size_exc:
        validate_and_decode_image(valid, config=tiny_limit_cfg)
    assert size_exc.value.code == "file_too_large"


def test_reject_decompression_bomb_and_small_dimensions(tmp_path: Path) -> None:
    img_path = tmp_path / "medium.png"
    _make_rgb_image(200, 200).save(img_path, format="PNG")

    bomb_cfg = ValidationConfig(max_image_pixels=10_000)
    with pytest.raises(ImageValidationError) as bomb_exc:
        validate_and_decode_image(img_path, config=bomb_cfg)
    assert bomb_exc.value.code == "decompression_bomb"

    small_img = tmp_path / "tiny.png"
    _make_rgb_image(32, 32).save(small_img, format="PNG")
    with pytest.raises(ImageValidationError) as dim_exc:
        validate_and_decode_image(small_img)
    assert dim_exc.value.code == "invalid_dimensions"


def test_signature_detector_and_normalization_roundtrip() -> None:
    assert detect_image_signature(b"\xff\xd8\xff\xe0rest") == "JPEG"
    assert detect_image_signature(b"\x89PNG\r\n\x1a\nrest") == "PNG"
    assert detect_image_signature(b"RIFF\x00\x00\x00\x00WEBP") == "WEBP"
    assert detect_image_signature(b"GIF89a") is None

    arr = np.array([[[0, 128, 255], [10, 20, 30]]], dtype=np.uint8)
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    normed = normalize_image(arr, scale_to_unit=True, mean=mean, std=std)
    assert normed.dtype == np.float32
    assert np.all(np.isfinite(normed))

    restored = denormalize_image(normed, mean=mean, std=std, from_unit=True)
    assert np.array_equal(restored, arr)
