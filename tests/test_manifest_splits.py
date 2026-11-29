"""Unit tests for dataset manifests and zero-leakage source-group splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from imagetrace.data.manifest import (
    ManifestRecord,
    read_manifest_csv,
    read_manifest_jsonl,
    write_manifest_csv,
    write_manifest_jsonl,
)
from imagetrace.data.splits import (
    apply_splits_to_records,
    assign_source_group_splits,
    build_split_summary,
    verify_no_source_leakage,
)


def _sample_records() -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    for idx in range(10):
        sid = f"src_{idx:04d}"
        records.append(
            ManifestRecord(
                source_id=sid,
                variant_id=f"{sid}__orig",
                relative_path=f"raw/{sid}.png",
                transformation="original",
                parameters={"width": 128, "height": 128},
                mask_path=None,
                split="train",
                source_name="synthetic_unit",
                license_notes="unit test synthetic",
            )
        )
        records.append(
            ManifestRecord(
                source_id=sid,
                variant_id=f"{sid}__jpeg50",
                relative_path=f"derived/{sid}_q50.png",
                transformation="jpeg_compression",
                parameters={"quality": 50},
                mask_path=f"masks/{sid}.png" if idx % 2 == 0 else None,
                split="train",
                source_name="synthetic_unit",
                license_notes="unit test synthetic",
            )
        )
    return records


def test_source_group_split_has_no_leakage_and_is_deterministic() -> None:
    records = _sample_records()
    source_ids = [r.source_id for r in records]

    map1 = assign_source_group_splits(source_ids, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)
    map2 = assign_source_group_splits(source_ids, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)
    assert map1 == map2
    assert set(map1.values()) == {"train", "val", "test"}

    split_records = apply_splits_to_records(records, map1)
    summary = build_split_summary(split_records)
    assert sum(v["unique_sources"] for v in summary.values()) == 10
    assert sum(v["records"] for v in summary.values()) == 20


def test_verify_no_source_leakage_detects_cross_split_source() -> None:
    records = _sample_records()[:2]
    leaked = [
        records[0].model_copy(update={"split": "train"}),
        records[1].model_copy(update={"split": "test"}),
    ]
    with pytest.raises(ValueError, match="Source leakage detected"):
        verify_no_source_leakage(leaked)


def test_csv_and_jsonl_roundtrip(tmp_path: Path) -> None:
    records = _sample_records()
    split_map = assign_source_group_splits([r.source_id for r in records], seed=7)
    split_records = apply_splits_to_records(records, split_map)

    csv_path = write_manifest_csv(split_records, tmp_path / "manifest.csv")
    jsonl_path = write_manifest_jsonl(split_records, tmp_path / "manifest.jsonl")

    assert read_manifest_csv(csv_path) == split_records
    assert read_manifest_jsonl(jsonl_path) == split_records
