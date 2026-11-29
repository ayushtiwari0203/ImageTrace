"""Dataset auditing: corruption checks, duplicate detection, and validation reports."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from pydantic import BaseModel, Field

from imagetrace.config import ValidationConfig
from imagetrace.data.validation import ImageValidationError, validate_and_decode_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def compute_dhash(image_rgb: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) hex string for near-duplicate checks."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size + 3) // 4
    return f"{value:0{hex_len}x}"


class RejectedFileEntry(BaseModel):
    """Details of a file that failed validation during dataset audit."""

    relative_path: str
    error_code: str
    reason: str


class DuplicateGroup(BaseModel):
    """Group of files sharing identical content hash or perceptual dHash."""

    hash_type: str
    digest: str
    files: list[str]


class DatasetValidationReport(BaseModel):
    """Structured dataset audit report with counts, rejections, and duplicates."""

    dataset_name: str
    audited_at_utc: str
    total_files_scanned: int
    valid_count: int
    rejected_count: int
    exact_duplicate_groups: list[DuplicateGroup] = Field(default_factory=list)
    near_duplicate_groups: list[DuplicateGroup] = Field(default_factory=list)
    rejected_files: list[RejectedFileEntry] = Field(default_factory=list)
    format_breakdown: dict[str, int] = Field(default_factory=dict)


def audit_image_directory(
    dataset_dir: Path,
    dataset_name: str,
    validation_config: Optional[ValidationConfig] = None,
    report_output_path: Optional[Path] = None,
) -> DatasetValidationReport:
    """Validate all image files in a directory and detect corruptions and duplicates."""
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    cfg = validation_config or ValidationConfig()
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    valid_count = 0
    rejected: list[RejectedFileEntry] = []
    sha_groups: dict[str, list[str]] = defaultdict(list)
    dhash_groups: dict[str, list[str]] = defaultdict(list)
    format_counts: dict[str, int] = defaultdict(int)

    for file_path in files:
        rel = file_path.relative_to(root).as_posix()
        try:
            validated = validate_and_decode_image(file_path, config=cfg)
        except ImageValidationError as exc:
            rejected.append(RejectedFileEntry(relative_path=rel, error_code=exc.code, reason=str(exc)))
            continue

        valid_count += 1
        format_counts[validated.detected_format] += 1
        sha_groups[validated.sha256].append(rel)
        dhash_groups[compute_dhash(validated.image_rgb)].append(rel)

    exact_dups = [
        DuplicateGroup(hash_type="sha256", digest=digest, files=paths)
        for digest, paths in sorted(sha_groups.items())
        if len(paths) > 1
    ]
    near_dups = [
        DuplicateGroup(hash_type="dhash64", digest=digest, files=paths)
        for digest, paths in sorted(dhash_groups.items())
        if len(paths) > 1
    ]

    report = DatasetValidationReport(
        dataset_name=dataset_name,
        audited_at_utc=datetime.now(timezone.utc).isoformat(),
        total_files_scanned=len(files),
        valid_count=valid_count,
        rejected_count=len(rejected),
        exact_duplicate_groups=exact_dups,
        near_duplicate_groups=near_dups,
        rejected_files=rejected,
        format_breakdown=dict(sorted(format_counts.items())),
    )
    if report_output_path is not None:
        out = Path(report_output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return report
