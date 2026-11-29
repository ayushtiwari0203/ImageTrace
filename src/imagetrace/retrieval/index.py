"""OpenCLIP + FAISS local visual similarity and source retrieval engine."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import faiss
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from imagetrace.data.audit import compute_dhash
from imagetrace.data.degradations import ForwardedImageSimulator
from imagetrace.data.manifest import ManifestRecord
from imagetrace.data.validation import compute_file_sha256
from imagetrace.models.registry import ModelRegistry, ModelRegistryEntry
from imagetrace.models.restoration.inference import select_device
from imagetrace.training.experiments import ExperimentRecord, ExperimentStore

RETRIEVAL_DISCLAIMER = (
    "Visual similarity candidates come exclusively from the local permission-cleared reference index "
    "and are not proof of original source or ownership."
)


class ReferenceItem(BaseModel):
    """Metadata for one indexed reference image."""

    ref_id: str
    source_id: str
    relative_path: str
    source_name: str
    license_notes: str
    sha256: str
    dhash64: str


class RetrievalCandidate(BaseModel):
    """One ranked visual similarity result."""

    rank: int
    ref_id: str
    source_id: str
    relative_path: str
    similarity_score: float
    source_name: str
    license_notes: str
    dhash_distance: int


@dataclass(frozen=True)
class RetrievalResponse:
    """Output of a local visual similarity query."""

    status: str
    candidates: list[RetrievalCandidate]
    index_size: int
    model_version: str
    device_used: str
    duration_ms: float
    warnings: list[str]
    disclaimer: str = RETRIEVAL_DISCLAIMER


def _hamming_hex(h1: str, h2: str) -> int:
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


class OpenCLIPEmbedder:
    """Lazy wrapper around OpenCLIP ViT-B-32 returning L2-normalized float32 embeddings."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        prefer_gpu: bool = True,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = select_device(prefer_gpu=prefer_gpu)
        self._model: Any = None
        self._preprocess: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            device=self.device,
        )
        model.eval()
        self._model = model
        self._preprocess = preprocess

    def embed_rgb(self, image_rgb: np.ndarray) -> np.ndarray:
        """Compute L2-normalized 1D float32 embedding for an RGB uint8 image."""
        import torch

        self._ensure_loaded()
        pil_img = Image.fromarray(image_rgb, mode="RGB")
        tensor = self._preprocess(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return feats.squeeze(0).cpu().numpy().astype(np.float32)


class LocalRetrievalIndex:
    """FAISS inner-product index paired with local reference metadata."""

    def __init__(
        self,
        project_root: Path,
        embed_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        model_version: str = "openclip_vit_b32_laion2b",
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.index_dir = self.project_root / "models" / "embeddings"
        self.faiss_path = self.index_dir / "reference.faiss"
        self.meta_path = self.index_dir / "reference_metadata.json"
        self.embed_fn = embed_fn
        self.model_version = model_version
        self._embedder: Optional[OpenCLIPEmbedder] = None
        self.index: Optional[faiss.Index] = None
        self.items: list[ReferenceItem] = []

    def _get_embed_fn(self) -> Callable[[np.ndarray], np.ndarray]:
        if self.embed_fn is not None:
            return self.embed_fn
        if self._embedder is None:
            self._embedder = OpenCLIPEmbedder()
        return self._embedder.embed_rgb

    def load(self) -> bool:
        """Load persisted FAISS index and metadata if present."""
        if not self.faiss_path.is_file() or not self.meta_path.is_file():
            return False
        self.index = faiss.read_index(str(self.faiss_path))
        raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.items = [ReferenceItem.model_validate(item) for item in raw.get("items", [])]
        self.model_version = str(raw.get("model_version", self.model_version))
        return len(self.items) == self.index.ntotal

    def save(self) -> None:
        """Persist FAISS index and reference metadata."""
        if self.index is None:
            raise RuntimeError("Cannot save empty retrieval index.")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.faiss_path))
        payload = {
            "model_version": self.model_version,
            "count": len(self.items),
            "items": [item.model_dump() for item in self.items],
        }
        self.meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def build_from_records(self, records: Sequence[ManifestRecord], save_index: bool = True) -> int:
        """Build or rebuild a fresh FAISS IndexFlatIP from manifest records."""
        embed = self._get_embed_fn()
        vectors: list[np.ndarray] = []
        items: list[ReferenceItem] = []

        for idx, rec in enumerate(records):
            img_path = self.project_root / rec.relative_path
            if not img_path.is_file():
                continue
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            vec = embed(rgb).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
            items.append(
                ReferenceItem(
                    ref_id=f"ref_{idx:05d}_{rec.source_id}",
                    source_id=rec.source_id,
                    relative_path=rec.relative_path,
                    source_name=rec.source_name,
                    license_notes=rec.license_notes,
                    sha256=compute_file_sha256(img_path),
                    dhash64=compute_dhash(rgb),
                )
            )

        if not vectors:
            raise ValueError("No valid images found to build retrieval index.")

        matrix = np.vstack(vectors).astype(np.float32)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self.index = index
        self.items = items
        if save_index:
            self.save()
        return len(items)

    def add_image(
        self,
        image_path: Path,
        source_id: str,
        source_name: str = "local_reference",
        license_notes: str = "User-added local reference",
    ) -> ReferenceItem:
        """Add a single image to the index and persist."""
        if self.index is None:
            self.load()
        embed = self._get_embed_fn()
        abs_path = Path(image_path).resolve()
        with Image.open(abs_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        vec = embed(rgb).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm

        if self.index is None:
            self.index = faiss.IndexFlatIP(vec.shape[0])
        self.index.add(vec.reshape(1, -1))
        rel = (
            abs_path.relative_to(self.project_root).as_posix()
            if abs_path.is_relative_to(self.project_root)
            else abs_path.name
        )
        item = ReferenceItem(
            ref_id=f"ref_{len(self.items):05d}_{source_id}",
            source_id=source_id,
            relative_path=rel,
            source_name=source_name,
            license_notes=license_notes,
            sha256=compute_file_sha256(abs_path),
            dhash64=compute_dhash(rgb),
        )
        self.items.append(item)
        self.save()
        return item

    def search(self, query_rgb: np.ndarray, top_k: int = 5) -> RetrievalResponse:
        """Query local FAISS index and return top-k visually similar candidates."""
        start = time.perf_counter()
        warnings: list[str] = [RETRIEVAL_DISCLAIMER]

        if self.index is None and not self.load():
            warnings.append("Reference index not built yet.")
            return RetrievalResponse(
                status="model_unavailable",
                candidates=[],
                index_size=0,
                model_version=self.model_version,
                device_used="cpu",
                duration_ms=(time.perf_counter() - start) * 1000.0,
                warnings=warnings,
            )

        assert self.index is not None
        if self.index.ntotal == 0:
            warnings.append("Reference index is empty.")
            return RetrievalResponse(
                status="completed",
                candidates=[],
                index_size=0,
                model_version=self.model_version,
                device_used="cpu",
                duration_ms=(time.perf_counter() - start) * 1000.0,
                warnings=warnings,
            )

        embed = self._get_embed_fn()
        vec = embed(query_rgb).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm

        k = min(max(1, int(top_k)), self.index.ntotal)
        scores, indices = self.index.search(vec.reshape(1, -1), k)
        query_dhash = compute_dhash(query_rgb)

        candidates: list[RetrievalCandidate] = []
        for rank_idx, (score, item_idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if int(item_idx) < 0 or int(item_idx) >= len(self.items):
                continue
            item = self.items[int(item_idx)]
            candidates.append(
                RetrievalCandidate(
                    rank=rank_idx,
                    ref_id=item.ref_id,
                    source_id=item.source_id,
                    relative_path=item.relative_path,
                    similarity_score=round(float(score), 6),
                    source_name=item.source_name,
                    license_notes=item.license_notes,
                    dhash_distance=_hamming_hex(query_dhash, item.dhash64),
                )
            )

        dev_used = str(self._embedder.device) if self._embedder is not None else "cpu"
        return RetrievalResponse(
            status="completed",
            candidates=candidates,
            index_size=self.index.ntotal,
            model_version=self.model_version,
            device_used=dev_used,
            duration_ms=(time.perf_counter() - start) * 1000.0,
            warnings=warnings,
        )


def evaluate_retrieval_on_transformed_queries(
    index: LocalRetrievalIndex,
    query_records: Sequence[ManifestRecord],
    seed: int = 42,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evaluate Top-1, Top-5, and Mean Reciprocal Rank (MRR) using transformed queries."""
    sim = ForwardedImageSimulator(seed=seed)
    presets = ["messaging_standard", "social_recompress", "screenshot_crop_blur"]

    top1_hits = 0
    top5_hits = 0
    reciprocal_ranks: list[float] = []
    evaluated = 0

    for idx, rec in enumerate(query_records):
        img_path = index.project_root / rec.relative_path
        if not img_path.is_file():
            continue
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        preset = presets[idx % len(presets)]
        degraded = sim.simulate(rgb, preset=preset, seed=seed + idx).image_rgb
        res = index.search(degraded, top_k=top_k)

        evaluated += 1
        found_rank: Optional[int] = None
        for cand in res.candidates:
            if cand.source_id == rec.source_id:
                found_rank = cand.rank
                break

        if found_rank == 1:
            top1_hits += 1
        if found_rank is not None and found_rank <= 5:
            top5_hits += 1
        reciprocal_ranks.append(1.0 / found_rank if found_rank is not None else 0.0)

    if evaluated == 0:
        raise ValueError("No valid query records found for retrieval evaluation.")

    return {
        "num_queries": evaluated,
        "index_size": index.index.ntotal if index.index is not None else 0,
        "top1_accuracy": round(top1_hits / evaluated, 4),
        "top5_accuracy": round(top5_hits / evaluated, 4),
        "mrr": round(float(np.mean(reciprocal_ranks)), 4),
    }


def register_retrieval_index(
    project_root: Path,
    index: LocalRetrievalIndex,
    metrics: dict[str, Any],
    dataset_version: str = "DIV2K_HR_plus_forensic_authentic",
    version: str = "1.0.0",
) -> ModelRegistryEntry:
    """Register the persisted FAISS retrieval index in ModelRegistry and ExperimentStore."""
    root = Path(project_root).resolve()
    registry = ModelRegistry(root)
    rel_faiss = index.faiss_path.relative_to(root).as_posix()
    entry = ModelRegistryEntry(
        model_id="retrieval_openclip_faiss",
        model_name="OpenCLIP + FAISS Reference Index",
        task="retrieval",
        architecture="OpenCLIP ViT-B-32 + FAISS IndexFlatIP",
        version=version,
        dataset_version=dataset_version,
        training_config={"model_name": "ViT-B-32", "pretrained": "laion2b_s34b_b79k", "index_size": len(index.items)},
        checkpoint_path=rel_faiss,
        evaluation_metrics=metrics,
        trained_at_utc=ExperimentRecord(
            experiment_id="tmp",
            task="retrieval",
            model_id="retrieval_openclip_faiss",
            version=version,
            dataset_version=dataset_version,
            device="cuda_or_cpu",
        ).created_at_utc,
        status="ready",
        notes="Local permission-cleared visual similarity index.",
    )
    registered = registry.register(entry)
    ExperimentStore(root).append(
        ExperimentRecord(
            experiment_id=f"retrieval_v{version}_{int(time.time())}",
            task="retrieval",
            model_id="retrieval_openclip_faiss",
            version=version,
            dataset_version=dataset_version,
            device="cuda_or_cpu",
            config=entry.training_config,
            test_metrics=metrics,
            checkpoint_path=rel_faiss,
            status="completed",
        )
    )
    return registered
