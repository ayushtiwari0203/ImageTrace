"""Tests for Phase 2 dataset auditing, duplicate detection, and ForwardedImageSimulator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from imagetrace.data.audit import audit_image_directory
from imagetrace.data.degradations import ForwardedImageSimulator


def _write_pattern_png(path: Path, offset: int = 0) -> None:
    y, x = np.mgrid[0:96, 0:96]
    arr = np.stack(
        [
            ((x * 3 + offset) % 256),
            ((y * 5 + offset) % 256),
            (((x + y) * 2 + offset) % 256),
        ],
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_audit_detects_duplicates_and_corruptions(tmp_path: Path) -> None:
    ds_dir = tmp_path / "sample_ds"
    ds_dir.mkdir()
    _write_pattern_png(ds_dir / "a.png", offset=0)
    _write_pattern_png(ds_dir / "a_dup.png", offset=0)
    _write_pattern_png(ds_dir / "b.png", offset=50)
    (ds_dir / "bad.jpg").write_text("corrupt", encoding="utf-8")

    report_path = tmp_path / "audit_report.json"
    report = audit_image_directory(ds_dir, dataset_name="unit_audit", report_output_path=report_path)

    assert report.total_files_scanned == 4
    assert report.valid_count == 3
    assert report.rejected_count == 1
    assert report.rejected_files[0].error_code == "unsupported_signature"
    assert len(report.exact_duplicate_groups) == 1
    assert sorted(report.exact_duplicate_groups[0].files) == ["a.png", "a_dup.png"]
    assert report_path.is_file()


def test_forwarded_image_simulator_presets() -> None:
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    sim = ForwardedImageSimulator(seed=42)

    for preset in sim.available_presets():
        r1 = sim.simulate(img, preset=preset)
        r2 = sim.simulate(img, preset=preset)
        assert np.array_equal(r1.image_rgb, r2.image_rgb)
        assert r1.transformation == f"forwarded_{preset}"

    with pytest.raises(ValueError, match="Unknown forwarding preset"):
        sim.simulate(img, preset="nonexistent")
