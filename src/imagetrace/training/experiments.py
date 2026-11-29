"""Experiment tracking log persisted locally as JSON Lines."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


class ExperimentRecord(BaseModel):
    """Immutable record of one actual training or evaluation run."""

    experiment_id: str
    task: str
    model_id: str
    version: str
    dataset_version: str
    device: str
    config: dict[str, Any] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list)
    test_metrics: dict[str, Any] = Field(default_factory=dict)
    checkpoint_path: Optional[str] = None
    duration_sec: float = 0.0
    status: str = "completed"
    created_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ExperimentStore:
    """Append-only JSONL experiment log under models/registry/experiments.jsonl."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root).resolve()
        self.log_path = self.project_root / "models" / "registry" / "experiments.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: ExperimentRecord) -> Path:
        """Append one completed or failed experiment record."""
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")
        return self.log_path

    def list_all(self) -> list[ExperimentRecord]:
        """Read all recorded experiments newest-first."""
        if not self.log_path.is_file():
            return []
        items: list[ExperimentRecord] = []
        with self.log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    items.append(ExperimentRecord.model_validate_json(stripped))
        return list(reversed(items))
