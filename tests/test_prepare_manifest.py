"""End-to-end integration test for scripts/prepare_manifest.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from imagetrace.config import load_data_config
from imagetrace.data.manifest import read_manifest_csv, read_manifest_jsonl
from imagetrace.data.splits import verify_no_source_leakage
from imagetrace.data.validation import compute_file_sha256


def _write_synthetic_png(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_prepare_manifest_script_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    derived_dir = tmp_path / "derived"
    manifest_dir = tmp_path / "manifests"
    raw_dir.mkdir(parents=True)

    original_hashes: dict[Path, str] = {}
    for i in range(6):
        img_file = raw_dir / f"source_{i}.png"
        _write_synthetic_png(img_file, seed=100 + i)
        original_hashes[img_file] = compute_file_sha256(img_file)

    # Add a spoofed/corrupt file that must be skipped safely without failing the pipeline.
    bad_file = raw_dir / "spoofed.jpg"
    bad_file.write_text("not an image", encoding="utf-8")

    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "data.yaml"
    script_path = project_root / "scripts" / "prepare_manifest.py"
    cfg = load_data_config(config_path)
    assert cfg.seed == 42

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--raw-dir",
            str(raw_dir),
            "--derived-dir",
            str(derived_dir),
            "--manifest-dir",
            str(manifest_dir),
            "--config",
            str(config_path),
            "--source-name",
            "synthetic_integration",
            "--license-notes",
            "test-only synthetic",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"skipped_count": 1' in proc.stdout

    # Originals must remain untouched.
    for path, expected_hash in original_hashes.items():
        assert compute_file_sha256(path) == expected_hash

    csv_records = read_manifest_csv(manifest_dir / "dataset_manifest.csv")
    jsonl_records = read_manifest_jsonl(manifest_dir / "dataset_manifest.jsonl")
    assert csv_records == jsonl_records
    assert len(csv_records) > 6

    counts = verify_no_source_leakage(csv_records)
    assert sum(counts.values()) == len(csv_records)
    assert counts["train"] > 0 and counts["val"] > 0 and counts["test"] > 0
