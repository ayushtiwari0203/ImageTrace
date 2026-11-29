"""Versioned /api/v1 FastAPI routes for ImageTrace AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

import torch
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from backend.app.schemas.api import (
    AnalyzeRequest,
    HardwareStatus,
    HealthResponse,
    JobStatusResponse,
    SingleImageActionRequest,
    UploadResponse,
)
from backend.app.services.job_manager import LocalJobManager
from imagetrace import __version__
from imagetrace.data.validation import ImageValidationError, validate_and_decode_image
from imagetrace.engines.metadata import inspect_image_metadata
from imagetrace.engines.pipeline import AnalysisStorage, ModuleOutcome, UnifiedAnalysisEngine
from imagetrace.models.registry import ModelRegistry
from imagetrace.reporting.report_builder import build_json_report, build_pdf_report
from imagetrace.retrieval.index import LocalRetrievalIndex
from imagetrace.training.experiments import ExperimentStore

router = APIRouter(prefix="/api/v1", tags=["imagetrace-v1"])


def _ctx(request: Request) -> tuple[Path, AnalysisStorage, UnifiedAnalysisEngine, LocalJobManager]:
    state = request.app.state
    return state.project_root, state.storage, state.engine, state.job_manager


def _hardware_status() -> HardwareStatus:
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        free_b, total_b = torch.cuda.mem_get_info()
        alloc_b = torch.cuda.memory_allocated()
        res_b = torch.cuda.memory_reserved()
        return HardwareStatus(
            cuda_available=True,
            device_name=torch.cuda.get_device_name(0),
            total_vram_mb=round(total_b / 1048576, 1),
            free_vram_mb=round(free_b / 1048576, 1),
            allocated_vram_mb=round(alloc_b / 1048576, 1),
            reserved_vram_mb=round(res_b / 1048576, 1),
            active_device="cuda",
        )
    return HardwareStatus(cuda_available=False, active_device="cpu")


def _dataset_summaries(project_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    manifests_root = project_root / "datasets" / "manifests"
    if not manifests_root.is_dir():
        return out
    for ds_dir in sorted(manifests_root.iterdir()):
        summary_file = ds_dir / "summary.json"
        if ds_dir.is_dir() and summary_file.is_file():
            try:
                out[ds_dir.name] = json.loads(summary_file.read_text(encoding="utf-8"))
            except Exception:
                continue
    return out


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    project_root, _, _, _ = _ctx(request)
    entries = ModelRegistry(project_root).list_verified()
    return HealthResponse(
        status="ok",
        version=__version__,
        hardware=_hardware_status(),
        models={e.model_id: e.status for e in entries},
        dataset_manifests=_dataset_summaries(project_root),
    )


@router.post("/images/upload", response_model=UploadResponse)
async def upload_image(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    _, storage, _, _ = _ctx(request)
    raw = await file.read()
    try:
        info = storage.store_upload(
            raw,
            file.filename or "upload.bin",
            content_type=file.content_type,
        )
    except ImageValidationError as exc:
        status_code = 413 if exc.code == "file_too_large" else 400
        raise HTTPException(status_code=status_code, detail={"code": exc.code, "message": str(exc)}) from exc

    return UploadResponse(
        image_id=info.image_id,
        original_filename=info.original_filename,
        detected_format=info.detected_format,
        mime_type=info.mime_type,
        width=info.width,
        height=info.height,
        file_size_bytes=info.file_size_bytes,
        sha256=info.sha256,
        preview_url=f"/api/v1/images/{info.image_id}/preview",
    )


@router.get("/images/{image_id}/preview")
def get_image_preview(request: Request, image_id: str) -> FileResponse:
    _, storage, _, _ = _ctx(request)
    try:
        path = storage.get_preview_path(image_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="image/png")


@router.delete("/images/{image_id}")
def delete_image(request: Request, image_id: str) -> dict[str, Any]:
    _, storage, _, _ = _ctx(request)
    try:
        return storage.delete_image(image_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/analyze", response_model=JobStatusResponse)
def start_analysis(request: Request, body: AnalyzeRequest) -> JobStatusResponse:
    _, storage, _, job_manager = _ctx(request)
    try:
        storage.get_image_info(body.image_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not body.modules:
        raise HTTPException(status_code=400, detail="At least one module must be selected.")
    return job_manager.submit_analysis(body.image_id, body.modules, top_k=body.top_k)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(request: Request, job_id: str) -> JobStatusResponse:
    _, _, _, job_manager = _ctx(request)
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return job


@router.post("/jobs/{job_id}/cancel", response_model=JobStatusResponse)
def cancel_job(request: Request, job_id: str) -> JobStatusResponse:
    _, _, _, job_manager = _ctx(request)
    job = job_manager.cancel_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return job


@router.get("/results/{analysis_id}")
def get_analysis_results(request: Request, analysis_id: str) -> dict[str, Any]:
    _, storage, _, _ = _ctx(request)
    try:
        res = storage.load_analysis(analysis_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return res.model_dump()


@router.get("/analyses")
def list_recent_analyses(request: Request, limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    _, storage, _, _ = _ctx(request)
    items = [r.model_dump() for r in storage.list_analyses(limit=limit)]
    return {"count": len(items), "analyses": items}


@router.post("/restore")
def run_restore_endpoint(request: Request, body: SingleImageActionRequest) -> dict[str, Any]:
    _, storage, engine, _ = _ctx(request)
    try:
        res = engine.run_analysis(body.image_id, modules=["restoration"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"analysis_id": res.analysis_id, "result": res.modules["restoration"].model_dump()}


@router.post("/detect")
def run_detect_endpoint(request: Request, body: SingleImageActionRequest) -> dict[str, Any]:
    _, _, engine, _ = _ctx(request)
    try:
        res = engine.run_analysis(body.image_id, modules=["classification"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"analysis_id": res.analysis_id, "result": res.modules["classification"].model_dump()}


@router.post("/localize")
def run_localize_endpoint(request: Request, body: SingleImageActionRequest) -> dict[str, Any]:
    _, _, engine, _ = _ctx(request)
    try:
        res = engine.run_analysis(body.image_id, modules=["localization"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"analysis_id": res.analysis_id, "result": res.modules["localization"].model_dump()}


@router.post("/source-search")
def run_source_search_endpoint(request: Request, body: SingleImageActionRequest) -> dict[str, Any]:
    _, _, engine, _ = _ctx(request)
    try:
        res = engine.run_analysis(body.image_id, modules=["retrieval"], top_k=body.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"analysis_id": res.analysis_id, "result": res.modules["retrieval"].model_dump()}


@router.get("/metadata/{image_id}")
def get_image_metadata(request: Request, image_id: str, include_gps: bool = True) -> dict[str, Any]:
    _, storage, _, _ = _ctx(request)
    try:
        original_path = storage.get_original_path(image_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    report = inspect_image_metadata(original_path, include_gps=include_gps)
    return report.model_dump()


@router.get("/report/{analysis_id}")
def get_analysis_report(
    request: Request,
    analysis_id: str,
    format: Literal["json", "pdf"] = "json",
    include_gps: bool = False,
) -> Any:
    _, storage, _, _ = _ctx(request)
    try:
        analysis = storage.load_analysis(analysis_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if format == "pdf":
        pdf_path = storage.reports_dir / f"{analysis_id}.pdf"
        build_pdf_report(analysis, pdf_path, include_gps=include_gps)
        return FileResponse(pdf_path, media_type="application/pdf", filename=f"imagetrace_report_{analysis_id[:8]}.pdf")

    return JSONResponse(content=build_json_report(analysis, include_gps=include_gps))


@router.get("/artifacts/{analysis_id}/{artifact_name}")
def get_derived_artifact(request: Request, analysis_id: str, artifact_name: str) -> FileResponse:
    _, storage, _, _ = _ctx(request)
    try:
        path = storage.get_derived_artifact(analysis_id, artifact_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="image/png")


@router.get("/reference-image/{ref_id}")
def get_reference_image(request: Request, ref_id: str) -> FileResponse:
    """Serve a local indexed reference image strictly by ref_id (no filesystem path input)."""
    project_root, _, _, _ = _ctx(request)
    index = LocalRetrievalIndex(project_root)
    if not index.load():
        raise HTTPException(status_code=404, detail="Reference index not built yet.")
    match = next((item for item in index.items if item.ref_id == ref_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Unknown ref_id: {ref_id}")
    abs_path = (project_root / match.relative_path).resolve()
    if not abs_path.is_file() or not abs_path.is_relative_to(project_root.resolve()):
        raise HTTPException(status_code=404, detail="Reference file missing.")
    return FileResponse(abs_path)


@router.get("/models")
def list_models(request: Request) -> dict[str, Any]:
    project_root, _, _, _ = _ctx(request)
    entries = ModelRegistry(project_root).list_verified()
    return {"hardware": _hardware_status().model_dump(), "models": [e.model_dump() for e in entries]}


@router.get("/experiments")
def list_experiments(request: Request) -> dict[str, Any]:
    project_root, _, _, _ = _ctx(request)
    records = ExperimentStore(project_root).list_all()
    return {"count": len(records), "experiments": [r.model_dump() for r in records]}


@router.get("/datasets")
def list_datasets(request: Request) -> dict[str, Any]:
    project_root, _, _, _ = _ctx(request)
    return {"datasets": _dataset_summaries(project_root)}
