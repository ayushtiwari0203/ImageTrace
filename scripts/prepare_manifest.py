"""CLI script to validate raw permitted images, generate derived variants, and write source-split manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from imagetrace.config import DataConfig, get_runtime_environment, load_data_config, set_global_seed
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
from imagetrace.data.manifest import (
    ManifestRecord,
    write_manifest_csv,
    write_manifest_jsonl,
)
from imagetrace.data.splits import (
    apply_splits_to_records,
    assign_source_group_splits,
    build_split_summary,
)
from imagetrace.data.validation import ImageValidationError, validate_and_decode_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _build_degradation_specs(cfg: DataConfig) -> list[tuple[str, Any]]:
    """Build deterministic list of (suffix, callable_returning_DegradationResult) from config."""
    specs: list[tuple[str, Any]] = []
    for q in cfg.degradations.jpeg_qualities:
        specs.append((f"jpeg_q{q}", lambda img, s, q=q: apply_jpeg_compression(img, quality=q, seed=s)))
    for sc in cfg.degradations.resize_scales:
        tag = str(sc).replace(".", "p")
        specs.append((f"resize_s{tag}", lambda img, s, sc=sc: apply_resize_roundtrip(img, scale=sc, seed=s)))
    for frac in cfg.degradations.crop_fractions:
        tag = str(frac).replace(".", "p")
        specs.append((f"crop_f{tag}", lambda img, s, frac=frac: apply_crop(img, fraction=frac, seed=s)))
    for sig in cfg.degradations.blur_sigmas:
        tag = str(sig).replace(".", "p")
        specs.append((f"blur_s{tag}", lambda img, s, sig=sig: apply_gaussian_blur(img, sigma=sig, seed=s)))
    for sig in cfg.degradations.noise_sigmas:
        tag = str(sig).replace(".", "p")
        specs.append((f"noise_s{tag}", lambda img, s, sig=sig: apply_gaussian_noise(img, sigma=sig, seed=s)))
    for idx, sched in enumerate(cfg.degradations.reencode_schedules):
        specs.append((f"reencode_{idx}", lambda img, s, sched=sched: apply_repeated_reencoding(img, qualities=sched, seed=s)))

    specs.append(
        (
            "combined_blur_jpeg",
            lambda img, s: apply_combined_degradations(
                img,
                steps=[
                    {"name": "gaussian_blur", "params": {"sigma": 1.0}},
                    {"name": "jpeg_compression", "params": {"quality": 50}},
                ],
                seed=s,
            ),
        )
    )
    return specs


def prepare_dataset_manifests(
    raw_dir: Path,
    derived_dir: Path,
    manifest_dir: Path,
    config: DataConfig,
    source_name: str,
    license_notes: str,
    generate_degradations: bool = True,
    root_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Validate raw images, optionally generate derived variants, split by source_id, and save manifests."""
    set_global_seed(config.seed)
    raw_path = Path(raw_dir).resolve()
    derived_path = Path(derived_dir).resolve()
    manifest_path = Path(manifest_dir).resolve()
    base_root = Path(root_dir).resolve() if root_dir is not None else raw_path.parent

    if not raw_path.is_dir():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_path}")

    candidate_files = sorted(
        p for p in raw_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    provisional_records: list[ManifestRecord] = []
    skipped_files: list[dict[str, str]] = []
    specs = _build_degradation_specs(config) if generate_degradations else []

    for file_idx, img_path in enumerate(candidate_files):
        try:
            validated = validate_and_decode_image(img_path, config=config.validation)
        except ImageValidationError as exc:
            skipped_files.append({"file": img_path.name, "error_code": exc.code, "reason": str(exc)})
            continue

        rel_orig = img_path.relative_to(base_root).as_posix() if img_path.is_relative_to(base_root) else img_path.name
        provisional_records.append(
            ManifestRecord(
                source_id=validated.source_id,
                variant_id=f"{validated.source_id}__orig",
                relative_path=rel_orig,
                transformation="original",
                parameters={
                    "sha256": validated.sha256,
                    "width": validated.width,
                    "height": validated.height,
                    "format": validated.detected_format,
                },
                mask_path=None,
                split="train",
                source_name=source_name,
                license_notes=license_notes,
            )
        )

        for spec_idx, (suffix, transform_fn) in enumerate(specs):
            variant_seed = config.seed + file_idx * 100 + spec_idx
            result = transform_fn(validated.image_rgb, variant_seed)
            out_file = derived_path / validated.source_id / f"{validated.source_id}__{suffix}.png"
            save_derived_image(result.image_rgb, out_file, fmt="PNG")
            rel_derived = out_file.relative_to(base_root).as_posix() if out_file.is_relative_to(base_root) else out_file.name
            provisional_records.append(
                ManifestRecord(
                    source_id=validated.source_id,
                    variant_id=f"{validated.source_id}__{suffix}",
                    relative_path=rel_derived,
                    transformation=result.transformation,
                    parameters={**result.parameters, "seed": result.seed},
                    mask_path=None,
                    split="train",
                    source_name=source_name,
                    license_notes=license_notes,
                )
            )

    split_map = assign_source_group_splits(
        [r.source_id for r in provisional_records],
        train_ratio=config.splits.train_ratio,
        val_ratio=config.splits.val_ratio,
        test_ratio=config.splits.test_ratio,
        seed=config.seed,
    )
    final_records = apply_splits_to_records(provisional_records, split_map)
    split_summary = build_split_summary(final_records)

    manifest_path.mkdir(parents=True, exist_ok=True)
    csv_path = write_manifest_csv(final_records, manifest_path / "dataset_manifest.csv")
    jsonl_path = write_manifest_jsonl(final_records, manifest_path / "dataset_manifest.jsonl")

    summary: dict[str, Any] = {
        "seed": config.seed,
        "environment": get_runtime_environment(),
        "total_scanned": len(candidate_files),
        "total_valid_records": len(final_records),
        "skipped_count": len(skipped_files),
        "skipped_files": skipped_files,
        "splits": split_summary,
        "outputs": {
            "csv": str(csv_path),
            "jsonl": str(jsonl_path),
        },
    }
    summary_path = manifest_path / "manifest_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments and run dataset manifest generation."""
    parser = argparse.ArgumentParser(description="Prepare validated, source-split ImageTrace dataset manifests.")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory of raw permitted source images.")
    parser.add_argument("--derived-dir", type=Path, required=True, help="Output directory for derived images.")
    parser.add_argument("--manifest-dir", type=Path, required=True, help="Output directory for CSV/JSONL manifests.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"), help="Path to YAML data config.")
    parser.add_argument("--source-name", type=str, required=True, help="Dataset provenance identifier.")
    parser.add_argument("--license-notes", type=str, required=True, help="License/usage restriction summary.")
    parser.add_argument("--no-degradations", action="store_true", help="Only index originals without generating variants.")
    args = parser.parse_args(argv)

    cfg = load_data_config(args.config)
    summary = prepare_dataset_manifests(
        raw_dir=args.raw_dir,
        derived_dir=args.derived_dir,
        manifest_dir=args.manifest_dir,
        config=cfg,
        source_name=args.source_name,
        license_notes=args.license_notes,
        generate_degradations=not args.no_degradations,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
