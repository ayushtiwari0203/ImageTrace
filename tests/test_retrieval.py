"""Tests for FAISS + OpenCLIP local retrieval engine using deterministic unit embedder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from imagetrace.data.manifest import ManifestRecord
from imagetrace.retrieval.index import LocalRetrievalIndex, evaluate_retrieval_on_transformed_queries


def _hist_embedder(image_rgb: np.ndarray) -> np.ndarray:
    """Fast deterministic 24-dim color histogram embedder for offline unit tests."""
    feats = []
    for ch in range(3):
        hist, _ = np.histogram(image_rgb[:, :, ch], bins=8, range=(0, 256))
        feats.append(hist.astype(np.float32))
    vec = np.concatenate(feats)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def test_local_retrieval_index_build_save_reload_and_evaluate(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    records: list[ManifestRecord] = []

    for i in range(5):
        rng = np.random.default_rng(100 + i)
        base_color = np.array([(i * 50) % 255, (255 - i * 45) % 255, (i * 30 + 40) % 255], dtype=np.uint8)
        arr = np.clip(
            base_color[None, None, :] + rng.integers(-15, 16, size=(96, 96, 3)),
            0,
            255,
        ).astype(np.uint8)
        img_path = raw_dir / f"ref_{i}.png"
        Image.fromarray(arr, mode="RGB").save(img_path)
        records.append(
            ManifestRecord(
                source_id=f"src_{i}",
                variant_id=f"src_{i}__orig",
                relative_path=f"raw/ref_{i}.png",
                transformation="original",
                parameters={},
                mask_path=None,
                split="test",
                source_name="unit",
                license_notes="unit",
            )
        )

    idx = LocalRetrievalIndex(tmp_path, embed_fn=_hist_embedder, model_version="test_hist")
    count = idx.build_from_records(records, save_index=True)
    assert count == 5

    reloaded = LocalRetrievalIndex(tmp_path, embed_fn=_hist_embedder)
    assert reloaded.load() is True
    assert len(reloaded.items) == 5

    metrics = evaluate_retrieval_on_transformed_queries(reloaded, records, seed=42, top_k=5)
    assert metrics["num_queries"] == 5
    assert metrics["top5_accuracy"] >= 0.6
    assert metrics["mrr"] > 0.4
