"""Unified AI analysis orchestration engine and safe UUID-keyed artifact storage."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Optional

from PIL import Image
from pydantic import BaseModel, Field

from imagetrace.config import ValidationConfig, resolve_configured_dir
from imagetrace.data.degradations import save_derived_image
from imagetrace.data.validation import (
    ALLOWED_UPLOAD_MIME_TYPES,
    ImageValidationError,
    normalize_mime_type,
    normalize_upload_extension,
    validate_and_decode_image,
)
from imagetrace.engines.metadata import inspect_image_metadata
from imagetrace.models.classifier.inference import ClassifierPredictor
from imagetrace.models.localization.inference import LocalizationPredictor
from imagetrace.models.registry import ModelRegistry
from imagetrace.models.restoration.inference import RestorationPredictor
from imagetrace.retrieval.index import LocalRetrievalIndex

ModuleName = Literal["metadata", "classification", "localization", "retrieval", "restoration"]
ModuleStatus = Literal["pending", "running", "completed", "failed", "model_unavailable"]
OverallStatus = Literal["queued", "running", "completed", "partial", "failed"]

ALL_MODULES: tuple[ModuleName, ...] = (
    "metadata",
    "classification",
    "localization",
    "retrieval",
    "restoration",
)

OBSERVATIONS_NOTICE = (
    "Direct file observations (hashes, dimensions, container metadata) are strictly separated from "
    "statistical model predictions (classification, localization), local similarity candidates (retrieval), "
    "and AI-estimated pixel synthesis (2x restoration). Model outputs are preliminary technical indicators, not legal proof."
)


class ModuleOutcome(BaseModel):
    """Standardized per-module result matching the API contract."""

    module: str
    status: ModuleStatus
    model_version: str
    duration_ms: float = 0.0
    output_references: dict[str, str] = Field(default_factory=dict)
    findings: dict[str, Any] = Field(default_factory=dict)
    confidence: Optional[float] = None
    warnings: list[str] = Field(default_factory=list)


class UnifiedAnalysisResult(BaseModel):
    """Consolidated investigation result across all selected modules."""

    analysis_id: str
    image_id: str
    created_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    overall_status: OverallStatus
    total_duration_ms: float = 0.0
    input_image: dict[str, Any] = Field(default_factory=dict)
    modules: dict[str, ModuleOutcome] = Field(default_factory=dict)
    observations_vs_estimates_notice: str = OBSERVATIONS_NOTICE
    warnings: list[str] = Field(default_factory=list)


class StoredImageInfo(BaseModel):
    """Metadata stored for an immutable uploaded image."""

    image_id: str
    original_filename: str
    stored_extension: str
    detected_format: str
    mime_type: str = "application/octet-stream"
    sha256: str
    source_id: str
    width: int
    height: int
    file_size_bytes: int
    uploaded_at_utc: str


class AnalysisStorage:
    """Manages immutable uploads, safe previews, derived artifacts, and user deletion."""

    def __init__(self, project_root: Path, validation_config: Optional[ValidationConfig] = None) -> None:
        self.project_root = Path(project_root).resolve()
        self.validation_config = validation_config or ValidationConfig()
        default_root = Path(__file__).resolve().parents[3]
        use_env = self.project_root == default_root
        self.uploads_dir = resolve_configured_dir(self.project_root, "IMAGETRACE_UPLOAD_DIR", "storage/uploads") if use_env else (self.project_root / "storage" / "uploads")
        self.previews_dir = resolve_configured_dir(self.project_root, "IMAGETRACE_PREVIEW_DIR", "storage/previews") if use_env else (self.project_root / "storage" / "previews")
        self.derived_dir = resolve_configured_dir(self.project_root, "IMAGETRACE_DERIVED_DIR", "storage/derived") if use_env else (self.project_root / "storage" / "derived")
        self.analyses_dir = resolve_configured_dir(self.project_root, "IMAGETRACE_ANALYSES_DIR", "storage/analyses") if use_env else (self.project_root / "storage" / "analyses")
        self.reports_dir = resolve_configured_dir(self.project_root, "IMAGETRACE_REPORT_DIR", "reports") if use_env else (self.project_root / "reports")
        for d in (self.uploads_dir, self.previews_dir, self.derived_dir, self.analyses_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)

    def _image_meta_path(self, image_id: str) -> Path:
        self._validate_uuid(image_id, "image_id")
        return self.uploads_dir / f"{image_id}.meta.json"

    @staticmethod
    def _validate_uuid(value: str, label: str) -> str:
        try:
            parsed = uuid.UUID(value)
        except ValueError as exc:
            raise ValueError(f"Invalid {label} format.") from exc
        if str(parsed) != value:
            raise ValueError(f"Invalid {label} canonical representation.")
        return value

    def store_upload(
        self,
        raw_bytes: bytes,
        original_filename: str,
        content_type: Optional[str] = None,
    ) -> StoredImageInfo:
        """Validate extension, MIME hint, signature, size, and decode; store original immutably."""
        if not raw_bytes:
            raise ImageValidationError("empty_file", "Uploaded file is empty.")
        if len(raw_bytes) > self.validation_config.max_file_bytes:
            raise ImageValidationError(
                "file_too_large",
                f"Upload size {len(raw_bytes)} bytes exceeds limit {self.validation_config.max_file_bytes}.",
            )

        normalized_ext = normalize_upload_extension(original_filename)
        if content_type:
            cleaned_mime = content_type.split(";", 1)[0].strip().lower()
            if cleaned_mime and cleaned_mime != "application/octet-stream" and cleaned_mime not in ALLOWED_UPLOAD_MIME_TYPES:
                raise ImageValidationError(
                    "unsupported_mime_type",
                    f"Unsupported MIME type '{cleaned_mime}'. Supported types: image/jpeg, image/png, image/webp.",
                )

        image_id = str(uuid.uuid4())
        temp_path = self.uploads_dir / f"{image_id}.tmp"
        temp_path.write_bytes(raw_bytes)
        try:
            validated = validate_and_decode_image(temp_path, config=self.validation_config)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

        ext_map = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
        if validated.detected_format == "JPEG" and normalized_ext in {".jpg", ".jpeg"}:
            ext = normalized_ext
        elif validated.detected_format == "PNG" and normalized_ext == ".png":
            ext = ".png"
        elif validated.detected_format == "WEBP" and normalized_ext == ".webp":
            ext = ".webp"
        else:
            ext = ext_map.get(validated.detected_format, ".bin")

        final_path = self.uploads_dir / f"{image_id}{ext}"
        temp_path.replace(final_path)

        # Create safe PNG preview separately
        preview_path = self.previews_dir / f"{image_id}_preview.png"
        save_derived_image(validated.image_rgb, preview_path, fmt="PNG")

        info = StoredImageInfo(
            image_id=image_id,
            original_filename=Path(original_filename).name[:128],
            stored_extension=ext,
            detected_format=validated.detected_format,
            mime_type=validated.mime_type or normalize_mime_type(validated.detected_format),
            sha256=validated.sha256,
            source_id=validated.source_id,
            width=validated.width,
            height=validated.height,
            file_size_bytes=validated.file_size_bytes,
            uploaded_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self._image_meta_path(image_id).write_text(info.model_dump_json(indent=2), encoding="utf-8")
        return info

    def get_image_info(self, image_id: str) -> StoredImageInfo:
        meta_path = self._image_meta_path(image_id)
        if not meta_path.is_file():
            raise FileNotFoundError(f"Unknown image_id: {image_id}")
        return StoredImageInfo.model_validate_json(meta_path.read_text(encoding="utf-8"))

    def get_original_path(self, image_id: str) -> Path:
        info = self.get_image_info(image_id)
        path = self.uploads_dir / f"{image_id}{info.stored_extension}"
        if not path.is_file():
            raise FileNotFoundError(f"Original file missing for image_id: {image_id}")
        return path

    def get_preview_path(self, image_id: str) -> Path:
        self._validate_uuid(image_id, "image_id")
        path = self.previews_dir / f"{image_id}_preview.png"
        if not path.is_file():
            raise FileNotFoundError(f"Preview missing for image_id: {image_id}")
        return path

    def save_analysis(self, result: UnifiedAnalysisResult) -> Path:
        self._validate_uuid(result.analysis_id, "analysis_id")
        out = self.analyses_dir / f"{result.analysis_id}.json"
        out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return out

    def load_analysis(self, analysis_id: str) -> UnifiedAnalysisResult:
        self._validate_uuid(analysis_id, "analysis_id")
        path = self.analyses_dir / f"{analysis_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Unknown analysis_id: {analysis_id}")
        return UnifiedAnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))

    def list_analyses(self, limit: int = 20) -> list[UnifiedAnalysisResult]:
        items: list[UnifiedAnalysisResult] = []
        for path in self.analyses_dir.glob("*.json"):
            try:
                items.append(UnifiedAnalysisResult.model_validate_json(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        items.sort(key=lambda r: r.created_at_utc, reverse=True)
        return items[:limit]

    def get_derived_artifact(self, analysis_id: str, artifact_name: str) -> Path:
        self._validate_uuid(analysis_id, "analysis_id")
        safe_name = Path(artifact_name).name
        if safe_name != artifact_name or ".." in safe_name:
            raise ValueError("Invalid artifact name.")
        target = (self.derived_dir / analysis_id / safe_name).resolve()
        expected_parent = (self.derived_dir / analysis_id).resolve()
        if target.parent != expected_parent or not target.is_file():
            raise FileNotFoundError(f"Artifact not found: {artifact_name}")
        return target

    def delete_image(self, image_id: str) -> dict[str, Any]:
        """Delete an uploaded image, its preview, and any analyses/derived artifacts linked to it."""
        info = self.get_image_info(image_id)
        (self.uploads_dir / f"{image_id}{info.stored_extension}").unlink(missing_ok=True)
        self._image_meta_path(image_id).unlink(missing_ok=True)
        (self.previews_dir / f"{image_id}_preview.png").unlink(missing_ok=True)

        removed_analyses: list[str] = []
        for path in list(self.analyses_dir.glob("*.json")):
            try:
                res = UnifiedAnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if res.image_id == image_id:
                removed_analyses.append(res.analysis_id)
                path.unlink(missing_ok=True)
                shutil.rmtree(self.derived_dir / res.analysis_id, ignore_errors=True)
                (self.reports_dir / f"{res.analysis_id}.pdf").unlink(missing_ok=True)

        return {"deleted_image_id": image_id, "deleted_analyses": removed_analyses}


class UnifiedAnalysisEngine:
    """Executes selected analysis modules independently with fault isolation."""

    def __init__(self, project_root: Path, storage: Optional[AnalysisStorage] = None) -> None:
        self.project_root = Path(project_root).resolve()
        self.storage = storage or AnalysisStorage(self.project_root)
        self.registry = ModelRegistry(self.project_root)

    def _artifact_url(self, analysis_id: str, filename: str) -> str:
        return f"/api/v1/artifacts/{analysis_id}/{filename}"

    def _run_metadata(self, original_path: Path) -> ModuleOutcome:
        report = inspect_image_metadata(original_path, include_gps=True)
        return ModuleOutcome(
            module="metadata",
            status="completed",
            model_version="piexif+pillow_v1",
            duration_ms=round(report.duration_ms, 2),
            findings=report.model_dump(),
            warnings=report.warnings,
        )

    def _run_classification(self, image_rgb: Any) -> ModuleOutcome:
        entry = self.registry.verify_entry("classifier_resnet18")
        if entry.status != "ready" or entry.checkpoint_path is None:
            return ModuleOutcome(
                module="classification",
                status="model_unavailable",
                model_version=entry.version,
                warnings=[entry.notes or "Model not trained yet."],
            )
        predictor = ClassifierPredictor(self.project_root / entry.checkpoint_path)
        pred = predictor.predict(image_rgb)
        return ModuleOutcome(
            module="classification",
            status="completed" if pred.status == "completed" else "model_unavailable",
            model_version=pred.model_version,
            duration_ms=round(pred.duration_ms, 2),
            findings={
                "predicted_class": pred.predicted_class,
                "probabilities": pred.probabilities,
                "device_used": pred.device_used,
                "disclaimer": pred.disclaimer,
            },
            confidence=pred.confidence,
            warnings=pred.warnings,
        )

    def _run_localization(self, image_rgb: Any, analysis_id: str) -> ModuleOutcome:
        entry = self.registry.verify_entry("localization_unet")
        if entry.status != "ready" or entry.checkpoint_path is None:
            return ModuleOutcome(
                module="localization",
                status="model_unavailable",
                model_version=entry.version,
                warnings=[entry.notes or "Model not trained yet."],
            )
        predictor = LocalizationPredictor(self.project_root / entry.checkpoint_path)
        pred = predictor.predict(image_rgb)
        if pred.status != "completed" or pred.overlay_rgb is None or pred.heatmap_rgb is None:
            return ModuleOutcome(
                module="localization",
                status="model_unavailable",
                model_version=pred.model_version,
                duration_ms=round(pred.duration_ms, 2),
                warnings=pred.warnings,
            )

        out_dir = self.storage.derived_dir / analysis_id
        save_derived_image(pred.heatmap_rgb, out_dir / "localization_heatmap.png", fmt="PNG")
        save_derived_image(pred.overlay_rgb, out_dir / "localization_overlay.png", fmt="PNG")
        return ModuleOutcome(
            module="localization",
            status="completed",
            model_version=pred.model_version,
            duration_ms=round(pred.duration_ms, 2),
            output_references={
                "heatmap_url": self._artifact_url(analysis_id, "localization_heatmap.png"),
                "overlay_url": self._artifact_url(analysis_id, "localization_overlay.png"),
            },
            findings={
                "suspected_area_ratio": pred.suspected_area_ratio,
                "max_probability": pred.max_probability,
                "device_used": pred.device_used,
                "disclaimer": pred.disclaimer,
            },
            confidence=pred.max_probability,
            warnings=pred.warnings,
        )

    def _run_retrieval(self, image_rgb: Any, top_k: int = 5) -> ModuleOutcome:
        entry = self.registry.verify_entry("retrieval_openclip_faiss")
        if entry.status != "ready":
            return ModuleOutcome(
                module="retrieval",
                status="model_unavailable",
                model_version=entry.version,
                warnings=[entry.notes or "Reference index not built yet."],
            )
        index = LocalRetrievalIndex(self.project_root)
        res = index.search(image_rgb, top_k=top_k)
        if res.status != "completed":
            return ModuleOutcome(
                module="retrieval",
                status="model_unavailable",
                model_version=res.model_version,
                duration_ms=round(res.duration_ms, 2),
                warnings=res.warnings,
            )
        return ModuleOutcome(
            module="retrieval",
            status="completed",
            model_version=res.model_version,
            duration_ms=round(res.duration_ms, 2),
            findings={
                "index_size": res.index_size,
                "candidates": [c.model_dump() for c in res.candidates],
                "device_used": res.device_used,
                "disclaimer": res.disclaimer,
            },
            confidence=res.candidates[0].similarity_score if res.candidates else None,
            warnings=res.warnings,
        )

    def _run_restoration(self, image_rgb: Any, analysis_id: str) -> ModuleOutcome:
        entry = self.registry.verify_entry("restoration_srcnn_2x")
        ckpt_path = self.project_root / entry.checkpoint_path if (entry.status == "ready" and entry.checkpoint_path) else None
        predictor = RestorationPredictor(ckpt_path)
        pred = predictor.predict(image_rgb)

        out_dir = self.storage.derived_dir / analysis_id
        save_derived_image(pred.bicubic_rgb, out_dir / "restored_bicubic_2x.png", fmt="PNG")
        refs = {"bicubic_url": self._artifact_url(analysis_id, "restored_bicubic_2x.png")}
        if pred.cnn_rgb is not None:
            save_derived_image(pred.cnn_rgb, out_dir / "restored_cnn_2x.png", fmt="PNG")
            refs["cnn_url"] = self._artifact_url(analysis_id, "restored_cnn_2x.png")

        return ModuleOutcome(
            module="restoration",
            status="completed",
            model_version=pred.model_version,
            duration_ms=round(pred.duration_ms, 2),
            output_references=refs,
            findings={
                "scale_factor": 2,
                "input_size": [int(image_rgb.shape[1]), int(image_rgb.shape[0])],
                "output_size": [int(pred.bicubic_rgb.shape[1]), int(pred.bicubic_rgb.shape[0])],
                "cnn_available": pred.cnn_rgb is not None,
                "device_used": pred.device_used,
                "disclaimer": pred.disclaimer,
            },
            warnings=pred.warnings,
        )

    def run_analysis(
        self,
        image_id: str,
        modules: Optional[Iterable[ModuleName]] = None,
        top_k: int = 5,
        on_module_update: Optional[Callable[[str, str], None]] = None,
    ) -> UnifiedAnalysisResult:
        """Execute selected modules for an uploaded image and persist unified results."""
        start = time.perf_counter()
        analysis_id = str(uuid.uuid4())
        info = self.storage.get_image_info(image_id)
        original_path = self.storage.get_original_path(image_id)
        validated = validate_and_decode_image(original_path, config=self.storage.validation_config)

        selected = list(modules) if modules is not None else list(ALL_MODULES)
        outcomes: dict[str, ModuleOutcome] = {}
        top_warnings: list[str] = []

        runners: dict[str, Callable[[], ModuleOutcome]] = {
            "metadata": lambda: self._run_metadata(original_path),
            "classification": lambda: self._run_classification(validated.image_rgb),
            "localization": lambda: self._run_localization(validated.image_rgb, analysis_id),
            "retrieval": lambda: self._run_retrieval(validated.image_rgb, top_k=top_k),
            "restoration": lambda: self._run_restoration(validated.image_rgb, analysis_id),
        }

        for mod in selected:
            if mod not in runners:
                outcomes[mod] = ModuleOutcome(
                    module=mod,
                    status="failed",
                    model_version="n/a",
                    warnings=[f"Unknown analysis module '{mod}'."],
                )
                continue
            if on_module_update:
                on_module_update(mod, "running")
            try:
                outcome = runners[mod]()
            except Exception as exc:
                outcome = ModuleOutcome(
                    module=mod,
                    status="failed",
                    model_version="unavailable",
                    warnings=[f"Module '{mod}' failed: {exc}"],
                )
            outcomes[mod] = outcome
            if on_module_update:
                on_module_update(mod, outcome.status)

        statuses = {o.status for o in outcomes.values()}
        if statuses == {"completed"}:
            overall: OverallStatus = "completed"
        elif "completed" in statuses:
            overall = "partial"
        elif statuses == {"failed"}:
            overall = "failed"
        else:
            overall = "partial"

        result = UnifiedAnalysisResult(
            analysis_id=analysis_id,
            image_id=image_id,
            overall_status=overall,
            total_duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
            input_image={
                "image_id": info.image_id,
                "original_filename": info.original_filename,
                "detected_format": info.detected_format,
                "mime_type": info.mime_type,
                "width": info.width,
                "height": info.height,
                "file_size_bytes": info.file_size_bytes,
                "sha256": info.sha256,
                "preview_url": f"/api/v1/images/{info.image_id}/preview",
            },
            modules=outcomes,
            warnings=top_warnings,
        )
        self.storage.save_analysis(result)
        return result
