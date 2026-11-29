"""Dataset manifest schema and deterministic CSV/JSONL serialization."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

SplitName = Literal["train", "val", "test"]

CSV_COLUMNS: tuple[str, ...] = (
    "source_id",
    "variant_id",
    "relative_path",
    "transformation",
    "parameters",
    "mask_path",
    "split",
    "source_name",
    "license_notes",
)


class ManifestRecord(BaseModel):
    """Canonical record describing one source or derived image in a dataset manifest."""

    source_id: str = Field(min_length=1)
    variant_id: str = Field(min_length=1)
    relative_path: str = Field(min_length=1)
    transformation: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    mask_path: Optional[str] = None
    split: SplitName
    source_name: str = Field(min_length=1)
    license_notes: str = Field(min_length=1)


def write_manifest_csv(records: Sequence[ManifestRecord], output_path: Path) -> Path:
    """Write manifest records to CSV with deterministic column ordering."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for record in records:
            row = record.model_dump()
            row["parameters"] = json.dumps(row["parameters"], sort_keys=True)
            row["mask_path"] = row["mask_path"] if row["mask_path"] is not None else ""
            writer.writerow(row)
    return dest


def read_manifest_csv(input_path: Path) -> list[ManifestRecord]:
    """Read and validate manifest records from CSV."""
    src = Path(input_path)
    records: list[ManifestRecord] = []
    with src.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_params = row.get("parameters") or "{}"
            raw_mask = row.get("mask_path")
            records.append(
                ManifestRecord(
                    source_id=row["source_id"],
                    variant_id=row["variant_id"],
                    relative_path=row["relative_path"],
                    transformation=row["transformation"],
                    parameters=json.loads(raw_params),
                    mask_path=raw_mask if raw_mask else None,
                    split=row["split"],  # type: ignore[arg-type]
                    source_name=row["source_name"],
                    license_notes=row["license_notes"],
                )
            )
    return records


def write_manifest_jsonl(records: Sequence[ManifestRecord], output_path: Path) -> Path:
    """Write manifest records to JSON Lines format."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
    return dest


def read_manifest_jsonl(input_path: Path) -> list[ManifestRecord]:
    """Read and validate manifest records from JSON Lines format."""
    src = Path(input_path)
    records: list[ManifestRecord] = []
    with src.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(ManifestRecord.model_validate_json(stripped))
    return records
