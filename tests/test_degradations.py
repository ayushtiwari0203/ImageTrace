"""Unit tests for deterministic image degradation generators."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from imagetrace.data.degradations import (
    apply_combined_degradations,
    apply_crop,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_repeated_reencoding,
    apply_resize_roundtrip,
    save_derived_image,
)


def _synthetic_rgb(h: int = 128, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(123)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_all_degradations_are_reproducible_and_non_mutating() -> None:
    src = _synthetic_rgb(128, 128)
    src_copy = src.copy()

    r1 = apply_jpeg_compression(src, quality=45, seed=7)
    r2 = apply_jpeg_compression(src, quality=45, seed=7)
    assert np.array_equal(r1.image_rgb, r2.image_rgb)
    assert r1.parameters == {"quality": 45}

    rs1 = apply_resize_roundtrip(src, scale=0.5, interpolation="bicubic", restore_size=True, seed=7)
    rs2 = apply_resize_roundtrip(src, scale=0.5, interpolation="bicubic", restore_size=True, seed=7)
    assert rs1.image_rgb.shape == src.shape
    assert np.array_equal(rs1.image_rgb, rs2.image_rgb)

    c1 = apply_crop(src, fraction=0.75, seed=11, mode="seeded")
    c2 = apply_crop(src, fraction=0.75, seed=11, mode="seeded")
    c3 = apply_crop(src, fraction=0.75, seed=99, mode="seeded")
    assert np.array_equal(c1.image_rgb, c2.image_rgb)
    assert c1.parameters == c2.parameters
    assert c1.image_rgb.shape == (96, 96, 3)
    assert c1.parameters != c3.parameters or not np.array_equal(c1.image_rgb, c3.image_rgb)

    b1 = apply_gaussian_blur(src, sigma=1.5, seed=7)
    b2 = apply_gaussian_blur(src, sigma=1.5, seed=7)
    assert np.array_equal(b1.image_rgb, b2.image_rgb)

    n1 = apply_gaussian_noise(src, sigma=15.0, seed=42)
    n2 = apply_gaussian_noise(src, sigma=15.0, seed=42)
    n3 = apply_gaussian_noise(src, sigma=15.0, seed=43)
    assert np.array_equal(n1.image_rgb, n2.image_rgb)
    assert not np.array_equal(n1.image_rgb, n3.image_rgb)

    rr1 = apply_repeated_reencoding(src, qualities=[80, 50], seed=7)
    rr2 = apply_repeated_reencoding(src, qualities=[80, 50], seed=7)
    assert np.array_equal(rr1.image_rgb, rr2.image_rgb)
    assert rr1.parameters["passes"] == 2

    comb1 = apply_combined_degradations(
        src,
        steps=[
            {"name": "gaussian_blur", "params": {"sigma": 1.0}},
            {"name": "gaussian_noise", "params": {"sigma": 10.0}},
            {"name": "jpeg_compression", "params": {"quality": 60}},
        ],
        seed=100,
    )
    comb2 = apply_combined_degradations(
        src,
        steps=[
            {"name": "gaussian_blur", "params": {"sigma": 1.0}},
            {"name": "gaussian_noise", "params": {"sigma": 10.0}},
            {"name": "jpeg_compression", "params": {"quality": 60}},
        ],
        seed=100,
    )
    assert np.array_equal(comb1.image_rgb, comb2.image_rgb)
    assert len(comb1.parameters["steps"]) == 3

    assert np.array_equal(src, src_copy)


def test_save_derived_image(tmp_path: Path) -> None:
    src = _synthetic_rgb(64, 64)
    out = save_derived_image(src, tmp_path / "nested" / "derived.png", fmt="PNG")
    assert out.is_file()
    assert out.stat().st_size > 0
