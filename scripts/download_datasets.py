"""Reproducible dataset fetcher, extractor, auditor, and manifest builder for ImageTrace AI."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from imagetrace.config import ValidationConfig, load_data_config
from imagetrace.data.audit import audit_image_directory
from imagetrace.data.manifest import ManifestRecord, write_manifest_csv, write_manifest_jsonl
from imagetrace.data.splits import (
    apply_splits_to_records,
    assign_source_group_splits,
    build_split_summary,
)
from imagetrace.data.validation import compute_file_sha256

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def prepare_div2k(project_root: Path, num_images: int = 60) -> dict[str, Any]:
    """Download DIV2K_train_HR images from HuggingFace, audit, and generate source-split manifests."""
    raw_dir = project_root / "datasets" / "raw" / "div2k_hr"
    manifest_dir = project_root / "datasets" / "manifests" / "div2k_restoration"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DIV2K] Ensuring {num_images} HR PNGs from mAiello00/DIV2K...", flush=True)
    for idx in range(1, num_images + 1):
        fname = f"{idx:04d}.png"
        dest = raw_dir / fname
        if not dest.is_file() or dest.stat().st_size == 0:
            cached = hf_hub_download(
                repo_id="mAiello00/DIV2K",
                filename=f"DIV2K_train_HR/{fname}",
                repo_type="dataset",
            )
            shutil.copy2(cached, dest)
        if idx % 15 == 0 or idx == num_images:
            print(f"[DIV2K] Prepared {idx}/{num_images} images", flush=True)

    cfg = load_data_config(project_root / "configs" / "data.yaml")
    audit_report = audit_image_directory(
        raw_dir,
        dataset_name="div2k_hr_subset",
        validation_config=ValidationConfig(max_file_bytes=50_000_000, max_image_pixels=25_000_000),
        report_output_path=manifest_dir / "audit_report.json",
    )

    records: list[ManifestRecord] = []
    for png_path in sorted(raw_dir.glob("*.png")):
        sha = compute_file_sha256(png_path)
        sid = f"div2k_{sha[:16]}"
        with Image.open(png_path) as im:
            w, h = im.size
        records.append(
            ManifestRecord(
                source_id=sid,
                variant_id=f"{sid}__hr",
                relative_path=png_path.relative_to(project_root).as_posix(),
                transformation="original_hr",
                parameters={"width": w, "height": h, "sha256": sha},
                mask_path=None,
                split="train",
                source_name="HF:mAiello00/DIV2K",
                license_notes="DIV2K academic/research use (Agustsson & Timofte, CVPRW 2017)",
            )
        )

    split_map = assign_source_group_splits(
        [r.source_id for r in records],
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=cfg.seed,
    )
    final_records = apply_splits_to_records(records, split_map)
    split_summary = build_split_summary(final_records)
    write_manifest_csv(final_records, manifest_dir / "dataset_manifest.csv")
    write_manifest_jsonl(final_records, manifest_dir / "dataset_manifest.jsonl")

    summary = {
        "dataset": "DIV2K_HR_subset",
        "num_images": len(final_records),
        "audit": audit_report.model_dump(),
        "splits": split_summary,
    }
    (manifest_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DIV2K] Done: {len(final_records)} records, splits={split_summary}", flush=True)
    return summary


def _extract_image_bytes(cell: Any) -> bytes:
    if isinstance(cell, dict) and "bytes" in cell and cell["bytes"] is not None:
        return bytes(cell["bytes"])
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    raise ValueError(f"Unsupported image cell format: {type(cell)}")


def _save_pil_rgb_and_mask(
    img_bytes: bytes,
    mask_bytes: bytes | None,
    img_out: Path,
    mask_out: Path | None,
) -> tuple[tuple[int, int], bool]:
    with Image.open(io.BytesIO(img_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if not img_out.is_file():
            img_out.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(img_out, format="PNG")

    has_nonzero_mask = False
    if mask_bytes is not None and mask_out is not None:
        with Image.open(io.BytesIO(mask_bytes)) as m:
            gray = m.convert("L")
            if gray.size != (w, h):
                gray = gray.resize((w, h), Image.NEAREST)
            arr = np.asarray(gray, dtype=np.uint8)
            binary = (arr > 127).astype(np.uint8) * 255
            has_nonzero_mask = bool(np.any(binary > 0))
            if not mask_out.is_file():
                mask_out.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(binary, mode="L").save(mask_out, format="PNG")
    return (w, h), has_nonzero_mask


def prepare_forensic_datasets(project_root: Path, shards_per_repo: int = 2) -> dict[str, Any]:
    """Download real authentic, tampered, and CASIA-v2.0 mask datasets and build unified manifest."""
    raw_auth = project_root / "datasets" / "raw" / "forensic_authentic"
    raw_fake_img = project_root / "datasets" / "raw" / "forensic_tampered" / "images"
    raw_fake_mask = project_root / "datasets" / "raw" / "forensic_tampered" / "masks"
    manifest_dir = project_root / "datasets" / "manifests" / "forensic_combined"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    records: list[ManifestRecord] = []
    seen_hashes: set[str] = set()

    def _add_sample(
        img_bytes: bytes,
        mask_bytes: bytes | None,
        label: int,
        sample_tag: str,
        source_name: str,
        license_notes: str,
        meta: dict[str, Any],
    ) -> None:
        sha = hashlib.sha256(img_bytes).hexdigest()
        if sha in seen_hashes:
            return
        seen_hashes.add(sha)
        sid = f"for_{sha[:16]}"
        if label == 0:
            img_out = raw_auth / f"{sid}__{sample_tag}.png"
            mask_out = None
        else:
            img_out = raw_fake_img / f"{sid}__{sample_tag}.png"
            mask_out = raw_fake_mask / f"{sid}__{sample_tag}_mask.png"

        try:
            (w, h), has_mask = _save_pil_rgb_and_mask(img_bytes, mask_bytes, img_out, mask_out)
        except Exception:
            return

        if w < 64 or h < 64 or w > 8192 or h > 8192:
            return

        records.append(
            ManifestRecord(
                source_id=sid,
                variant_id=f"{sid}__orig",
                relative_path=img_out.relative_to(project_root).as_posix(),
                transformation="authentic" if label == 0 else "tampered",
                parameters={
                    "label": label,
                    "label_name": "authentic" if label == 0 else "manipulated",
                    "width": w,
                    "height": h,
                    "has_nonzero_mask": has_mask,
                    "sha256": sha,
                    **meta,
                },
                mask_path=mask_out.relative_to(project_root).as_posix() if mask_out is not None else None,
                split="train",
                source_name=source_name,
                license_notes=license_notes,
            )
        )

    for shard_idx in range(shards_per_repo):
        shard_name = f"data/cross_test-{shard_idx:05d}.parquet"
        print(f"[Forensic] Fetching Real shard {shard_name}...", flush=True)
        pq_path = hf_hub_download(
            repo_id="KhangTruong/Tampered-Images-Combined-Dataset-Real",
            filename=shard_name,
            repo_type="dataset",
        )
        table = pq.read_table(pq_path)
        for row_idx in range(len(table)):
            img_bytes = _extract_image_bytes(table["image"][row_idx].as_py())
            ds_name = str(table["dataset"][row_idx].as_py())
            method_name = str(table["method"][row_idx].as_py())
            _add_sample(
                img_bytes=img_bytes,
                mask_bytes=None,
                label=0,
                sample_tag=f"real_s{shard_idx}_{row_idx}",
                source_name=f"HF:TamperedCombinedReal/{ds_name}",
                license_notes="CC-BY-SA-4.0 (KhangTruong/Tampered-Images-Combined-Dataset-Real)",
                meta={"origin_dataset": ds_name, "method": method_name},
            )

    for shard_idx in range(shards_per_repo):
        shard_name = f"data/cross_test-{shard_idx:05d}.parquet"
        print(f"[Forensic] Fetching Fake shard {shard_name}...", flush=True)
        pq_path = hf_hub_download(
            repo_id="KhangTruong/Tampered-Images-Combined-Dataset-Fake",
            filename=shard_name,
            repo_type="dataset",
        )
        table = pq.read_table(pq_path)
        for row_idx in range(len(table)):
            img_bytes = _extract_image_bytes(table["image"][row_idx].as_py())
            mask_bytes = _extract_image_bytes(table["mask"][row_idx].as_py())
            ds_name = str(table["dataset"][row_idx].as_py())
            method_name = str(table["method"][row_idx].as_py())
            _add_sample(
                img_bytes=img_bytes,
                mask_bytes=mask_bytes,
                label=1,
                sample_tag=f"fake_s{shard_idx}_{row_idx}",
                source_name=f"HF:TamperedCombinedFake/{ds_name}",
                license_notes="CC-BY-SA-4.0 (KhangTruong/Tampered-Images-Combined-Dataset-Fake)",
                meta={"origin_dataset": ds_name, "method": method_name},
            )

    casia_shards = [
        "data/train/train-00000-of-00012.parquet",
        "data/validation/validation-00000-of-00002.parquet",
    ]
    for shard_idx, shard_name in enumerate(casia_shards):
        print(f"[Forensic] Fetching CASIA-v2.0-Fake shard {shard_name}...", flush=True)
        pq_path = hf_hub_download(
            repo_id="KhangTruong/Casia-v2.0-Fake",
            filename=shard_name,
            repo_type="dataset",
        )
        table = pq.read_table(pq_path)
        for row_idx in range(len(table)):
            img_bytes = _extract_image_bytes(table["image"][row_idx].as_py())
            mask_bytes = _extract_image_bytes(table["mask"][row_idx].as_py())
            _add_sample(
                img_bytes=img_bytes,
                mask_bytes=mask_bytes,
                label=1,
                sample_tag=f"casia2_s{shard_idx}_{row_idx}",
                source_name="HF:Casia-v2.0-Fake",
                license_notes="CC-BY-SA-4.0 (KhangTruong/Casia-v2.0-Fake / CASIA v2.0)",
                meta={"origin_dataset": "CASIA-v2.0", "method": "splicing_or_copymove"},
            )

    split_map = assign_source_group_splits(
        [r.source_id for r in records],
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    final_records = apply_splits_to_records(records, split_map)
    split_summary = build_split_summary(final_records)
    write_manifest_csv(final_records, manifest_dir / "dataset_manifest.csv")
    write_manifest_jsonl(final_records, manifest_dir / "dataset_manifest.jsonl")

    label_counts = {
        "authentic": sum(1 for r in final_records if r.parameters.get("label") == 0),
        "manipulated": sum(1 for r in final_records if r.parameters.get("label") == 1),
        "with_nonzero_mask": sum(1 for r in final_records if r.parameters.get("has_nonzero_mask") is True),
    }
    audit_auth = audit_image_directory(
        raw_auth,
        dataset_name="forensic_authentic",
        validation_config=ValidationConfig(max_file_bytes=50_000_000, max_image_pixels=25_000_000),
        report_output_path=manifest_dir / "audit_authentic.json",
    )
    audit_fake = audit_image_directory(
        raw_fake_img,
        dataset_name="forensic_tampered",
        validation_config=ValidationConfig(max_file_bytes=50_000_000, max_image_pixels=25_000_000),
        report_output_path=manifest_dir / "audit_tampered.json",
    )

    summary = {
        "total_records": len(final_records),
        "label_counts": label_counts,
        "splits": split_summary,
        "audit_authentic": {
            "valid_count": audit_auth.valid_count,
            "rejected_count": audit_auth.rejected_count,
            "exact_duplicates": len(audit_auth.exact_duplicate_groups),
        },
        "audit_tampered": {
            "valid_count": audit_fake.valid_count,
            "rejected_count": audit_fake.rejected_count,
            "exact_duplicates": len(audit_fake.exact_duplicate_groups),
        },
    }
    (manifest_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Forensic] Done: {label_counts}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and prepare ImageTrace AI datasets.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--only", choices=["all", "div2k", "forensic"], default="all")
    parser.add_argument("--div2k-count", type=int, default=60)
    parser.add_argument("--shards", type=int, default=2)
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.only in {"all", "div2k"}:
        out["div2k"] = prepare_div2k(args.project_root, num_images=args.div2k_count)
    if args.only in {"all", "forensic"}:
        out["forensic"] = prepare_forensic_datasets(args.project_root, shards_per_repo=args.shards)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
