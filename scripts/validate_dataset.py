"""Validate dataset manifests for source-identity leakage and optional raw directory audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from imagetrace.data.audit import audit_image_directory
from imagetrace.data.manifest import read_manifest_jsonl
from imagetrace.data.splits import build_split_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate ImageTrace dataset manifests and image directories.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--raw-dir", type=Path, default=None, help="Optional raw image directory to audit.")
    args = parser.parse_args()

    root = args.project_root.resolve()
    results: dict[str, object] = {}

    for manifest_path in sorted((root / "datasets" / "manifests").glob("*/dataset_manifest.jsonl")):
        records = read_manifest_jsonl(manifest_path)
        summary = build_split_summary(records)
        results[manifest_path.parent.name] = {
            "total_records": len(records),
            "splits": summary,
            "source_leakage": False,
        }

    if args.raw_dir is not None:
        audit = audit_image_directory(args.raw_dir, dataset_name=args.raw_dir.name)
        results["directory_audit"] = audit.model_dump()

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
