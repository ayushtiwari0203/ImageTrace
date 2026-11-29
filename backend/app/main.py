"""FastAPI application entrypoint for ImageTrace AI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1.routes import router as v1_router
from backend.app.services.job_manager import LocalJobManager
from imagetrace import __version__
from imagetrace.config import ValidationConfig
from imagetrace.engines.pipeline import AnalysisStorage, UnifiedAnalysisEngine


def create_app(
    project_root: Optional[Path] = None,
    validation_config: Optional[ValidationConfig] = None,
) -> FastAPI:
    """Create configured FastAPI app bound to a project root directory."""
    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[2]
    env_max_bytes = os.getenv("IMAGETRACE_MAX_UPLOAD_BYTES")
    env_max_pixels = os.getenv("IMAGETRACE_MAX_IMAGE_PIXELS")
    if validation_config is None and (env_max_bytes or env_max_pixels):
        validation_config = ValidationConfig(
            max_file_bytes=int(env_max_bytes) if env_max_bytes else 20_971_520,
            max_image_pixels=int(env_max_pixels) if env_max_pixels else 25_000_000,
        )

    storage = AnalysisStorage(root, validation_config=validation_config)
    engine = UnifiedAnalysisEngine(root, storage=storage)
    job_manager = LocalJobManager(engine=engine, max_workers=1)

    app = FastAPI(
        title="ImageTrace AI API",
        version=__version__,
        description="Reproducible deep-learning image restoration, forensics, localization, retrieval, and metadata API.",
    )
    app.state.project_root = root
    app.state.storage = storage
    app.state.engine = engine
    app.state.job_manager = job_manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    app.include_router(v1_router)
    return app


app = create_app()
