"""Centralized Model Registry tracking checkpoints, hashes, configs, and metrics."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from imagetrace.data.validation import compute_file_sha256

ModelTask = Literal["restoration", "classification", "localization", "retrieval"]
ModelAvailability = Literal["not_trained", "ready", "corrupted", "unavailable"]


class ModelRegistryEntry(BaseModel):
    """Metadata record for a trainable model or retrieval index in ImageTrace AI."""

    model_id: str
    model_name: str
    task: ModelTask
    architecture: str
    version: str
    dataset_version: str = "unassigned"
    training_config: dict[str, Any] = Field(default_factory=dict)
    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    evaluation_metrics: dict[str, Any] = Field(default_factory=dict)
    trained_at_utc: Optional[str] = None
    status: ModelAvailability = "not_trained"
    notes: Optional[str] = None


DEFAULT_REGISTRY_ENTRIES: list[ModelRegistryEntry] = [
    ModelRegistryEntry(
        model_id="restoration_srcnn_2x",
        model_name="2x Residual Super-Resolution CNN",
        task="restoration",
        architecture="ResidualSRNet (2x PixelShuffle + Bicubic Residual)",
        version="0.1.0-untrained",
        status="not_trained",
        notes="Model not trained yet.",
    ),
    ModelRegistryEntry(
        model_id="classifier_resnet18",
        model_name="Manipulation Classifier (ResNet18)",
        task="classification",
        architecture="ResNet18 (Binary Authentic vs Manipulated)",
        version="0.1.0-untrained",
        status="not_trained",
        notes="Model not trained yet.",
    ),
    ModelRegistryEntry(
        model_id="localization_unet",
        model_name="Tampering Localization U-Net",
        task="localization",
        architecture="CompactUNet (Pixel-level Mask Probability)",
        version="0.1.0-untrained",
        status="not_trained",
        notes="Model not trained yet.",
    ),
    ModelRegistryEntry(
        model_id="retrieval_openclip_faiss",
        model_name="OpenCLIP + FAISS Reference Index",
        task="retrieval",
        architecture="OpenCLIP ViT-B-32 + FAISS IndexFlatIP",
        version="0.1.0-untrained",
        status="not_trained",
        notes="Reference index not built yet.",
    ),
]


class ModelRegistry:
    """Persistent JSON registry verifying checkpoint existence and integrity."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root).resolve()
        self.registry_path = self.project_root / "models" / "registry" / "registry.json"
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, ModelRegistryEntry]:
        """Load registry entries, seeding defaults if registry does not yet exist."""
        if not self.registry_path.is_file():
            seeded = {e.model_id: e for e in DEFAULT_REGISTRY_ENTRIES}
            self.save(seeded)
            return seeded

        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        entries: dict[str, ModelRegistryEntry] = {}
        for item in raw.get("models", []):
            entry = ModelRegistryEntry.model_validate(item)
            entries[entry.model_id] = entry
        for default_entry in DEFAULT_REGISTRY_ENTRIES:
            entries.setdefault(default_entry.model_id, default_entry)
        return entries

    def save(self, entries: dict[str, ModelRegistryEntry]) -> Path:
        """Persist registry dictionary deterministically."""
        payload = {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "models": [entries[k].model_dump() for k in sorted(entries.keys())],
        }
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.registry_path

    def register(self, entry: ModelRegistryEntry) -> ModelRegistryEntry:
        """Insert or update a model entry and verify its checkpoint hash if present."""
        entries = self.load()
        if entry.checkpoint_path is not None:
            ckpt = self.project_root / entry.checkpoint_path
            if ckpt.is_file():
                sha = compute_file_sha256(ckpt)
                entry = entry.model_copy(update={"checkpoint_sha256": sha, "status": "ready"})
            else:
                entry = entry.model_copy(
                    update={"status": "unavailable", "notes": f"Checkpoint missing: {entry.checkpoint_path}"}
                )
        entries[entry.model_id] = entry
        self.save(entries)
        return entry

    def verify_entry(self, model_id: str) -> ModelRegistryEntry:
        """Verify live checkpoint presence and SHA-256 integrity for a model_id."""
        entries = self.load()
        if model_id not in entries:
            raise KeyError(f"Unknown model_id: {model_id}")
        entry = entries[model_id]
        if entry.status == "not_trained" or entry.checkpoint_path is None:
            return entry.model_copy(update={"status": "not_trained", "notes": "Model not trained yet."})

        ckpt = self.project_root / entry.checkpoint_path
        if not ckpt.is_file():
            return entry.model_copy(
                update={
                    "status": "unavailable",
                    "notes": f"Checkpoint file missing at {entry.checkpoint_path}.",
                }
            )

        if entry.checkpoint_sha256 is not None:
            actual_sha = compute_file_sha256(ckpt)
            if actual_sha != entry.checkpoint_sha256:
                return entry.model_copy(
                    update={
                        "status": "corrupted",
                        "notes": f"Checkpoint checksum mismatch for {entry.checkpoint_path}.",
                    }
                )
        return entry.model_copy(update={"status": "ready"})

    def list_verified(self) -> list[ModelRegistryEntry]:
        """Return all registered models with live verified checkpoint status."""
        entries = self.load()
        return [self.verify_entry(mid) for mid in sorted(entries.keys())]
