"""Build and evaluate the local OpenCLIP + FAISS reference retrieval index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from imagetrace.data.manifest import ManifestRecord, read_manifest_jsonl
from imagetrace.retrieval.index import (
    LocalRetrievalIndex,
    OpenCLIPEmbedder,
    evaluate_retrieval_on_transformed_queries,
    register_retrieval_index,
)


def build_and_evaluate_retrieval(
    project_root: Path,
    div2k_manifest: Path,
    forensic_manifest: Path,
    max_forensic_refs: int = 240,
    num_queries: int = 40,
    version: str = "1.0.0",
) -> dict[str, Any]:
    """Index clean reference images locally, evaluate Top-1/Top-5/MRR, and register."""
    root = Path(project_root).resolve()
    div2k_recs = read_manifest_jsonl(div2k_manifest)
    for_recs = [
        r for r in read_manifest_jsonl(forensic_manifest)
        if r.parameters.get("label") == 0
    ]

    # Combine all 60 DIV2K clean images + deterministic subset of authentic forensic images
    ref_records: list[ManifestRecord] = list(div2k_recs) + for_recs[:max_forensic_refs]
    embedder = OpenCLIPEmbedder(model_name="ViT-B-32", pretrained="laion2b_s34b_b79k", prefer_gpu=True)
    index = LocalRetrievalIndex(
        root,
        embed_fn=embedder.embed_rgb,
        model_version="openclip_vit_b32_laion2b",
    )

    print(f"[Retrieval] Indexing {len(ref_records)} local reference images...", flush=True)
    indexed_count = index.build_from_records(ref_records, save_index=True)
    print(f"[Retrieval] Built FAISS index with {indexed_count} vectors.", flush=True)

    # Evaluate on held-out test sources + additional indexed sources using ForwardedImageSimulator
    test_queries = [r for r in div2k_recs if r.split == "test"] + [
        r for r in for_recs[:max_forensic_refs] if r.split == "test"
    ]
    eval_queries = test_queries[:num_queries] if test_queries else ref_records[:num_queries]
    metrics = evaluate_retrieval_on_transformed_queries(index, eval_queries, seed=42, top_k=5)
    registered = register_retrieval_index(
        root,
        index,
        metrics=metrics,
        dataset_version=f"DIV2K_60_plus_ForensicAuth_{min(max_forensic_refs, len(for_recs))}",
        version=version,
    )

    out = {"model": registered.model_dump(), "metrics": metrics}
    rep_path = root / "reports" / "retrieval_evaluation.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and evaluate local OpenCLIP + FAISS index.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--max-forensic-refs", type=int, default=240)
    parser.add_argument("--num-queries", type=int, default=40)
    parser.add_argument("--version", type=str, default="1.0.0")
    args = parser.parse_args()

    res = build_and_evaluate_retrieval(
        project_root=args.project_root,
        div2k_manifest=args.project_root / "datasets" / "manifests" / "div2k_restoration" / "dataset_manifest.jsonl",
        forensic_manifest=args.project_root / "datasets" / "manifests" / "forensic_combined" / "dataset_manifest.jsonl",
        max_forensic_refs=args.max_forensic_refs,
        num_queries=args.num_queries,
        version=args.version,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
