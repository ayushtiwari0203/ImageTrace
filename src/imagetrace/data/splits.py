"""Source-identity grouped splitting and leakage verification."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from imagetrace.data.manifest import ManifestRecord, SplitName


def assign_source_group_splits(
    source_ids: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, SplitName]:
    """Assign each unique source_id deterministically to train, val, or test."""
    if train_ratio < 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError("Split ratios must be non-negative.")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    unique_sources = sorted(set(source_ids))
    if not unique_sources:
        return {}

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique_sources))
    shuffled = [unique_sources[int(i)] for i in order]
    n = len(shuffled)

    n_val = int(round(n * val_ratio)) if val_ratio > 0 else 0
    n_test = int(round(n * test_ratio)) if test_ratio > 0 else 0
    if n >= 3:
        if val_ratio > 0 and n_val == 0:
            n_val = 1
        if test_ratio > 0 and n_test == 0:
            n_test = 1
    while n_val + n_test >= n and n > 1:
        if n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
    n_train = n - n_val - n_test

    mapping: dict[str, SplitName] = {}
    for sid in shuffled[:n_train]:
        mapping[sid] = "train"
    for sid in shuffled[n_train : n_train + n_val]:
        mapping[sid] = "val"
    for sid in shuffled[n_train + n_val :]:
        mapping[sid] = "test"
    return mapping


def apply_splits_to_records(
    records: Sequence[ManifestRecord],
    split_map: Mapping[str, SplitName],
) -> list[ManifestRecord]:
    """Return new ManifestRecord instances updated with their source_id split."""
    updated: list[ManifestRecord] = []
    for record in records:
        if record.source_id not in split_map:
            raise KeyError(f"Missing split assignment for source_id='{record.source_id}'.")
        updated.append(record.model_copy(update={"split": split_map[record.source_id]}))
    return updated


def verify_no_source_leakage(records: Sequence[ManifestRecord]) -> dict[str, int]:
    """Ensure no source_id appears in multiple splits and return split counts."""
    source_splits: dict[str, set[SplitName]] = defaultdict(set)
    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for record in records:
        source_splits[record.source_id].add(record.split)
        counts[record.split] += 1

    leaking = sorted(sid for sid, splits in source_splits.items() if len(splits) > 1)
    if leaking:
        raise ValueError(
            f"Source leakage detected across splits for {len(leaking)} source_id(s): "
            f"{', '.join(leaking[:5])}"
        )
    return counts


def build_split_summary(records: Sequence[ManifestRecord]) -> dict[str, dict[str, int]]:
    """Summarize record counts and unique source_id counts per split after leakage check."""
    record_counts = verify_no_source_leakage(records)
    sources_per_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for record in records:
        sources_per_split[record.split].add(record.source_id)

    return {
        split: {
            "records": record_counts[split],
            "unique_sources": len(sources_per_split[split]),
        }
        for split in ("train", "val", "test")
    }
