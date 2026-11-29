"""Pydantic v2 request and response schemas for the ImageTrace AI v1 API."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from imagetrace.engines.pipeline import ModuleName


class UploadResponse(BaseModel):
    image_id: str
    original_filename: str
    detected_format: str
    mime_type: str = "image/jpeg"
    width: int
    height: int
    file_size_bytes: int
    sha256: str
    preview_url: str


class AnalyzeRequest(BaseModel):
    image_id: str
    modules: list[ModuleName] = Field(
        default_factory=lambda: ["metadata", "classification", "localization", "retrieval", "restoration"]
    )
    top_k: int = Field(default=5, ge=1, le=20)


class SingleImageActionRequest(BaseModel):
    image_id: str
    top_k: int = Field(default=5, ge=1, le=20)


class JobStatusResponse(BaseModel):
    job_id: str
    image_id: str
    status: Literal["queued", "running", "completed", "partial", "failed", "cancelled"]
    requested_modules: list[str]
    module_statuses: dict[str, str]
    analysis_id: Optional[str] = None
    error: Optional[str] = None
    created_at_utc: str
    updated_at_utc: str


class HardwareStatus(BaseModel):
    cuda_available: bool
    device_name: Optional[str] = None
    total_vram_mb: Optional[float] = None
    free_vram_mb: Optional[float] = None
    allocated_vram_mb: Optional[float] = None
    reserved_vram_mb: Optional[float] = None
    active_device: str


class HealthResponse(BaseModel):
    status: str
    version: str
    hardware: HardwareStatus
    models: dict[str, str]
    dataset_manifests: dict[str, Any] = Field(default_factory=dict)
