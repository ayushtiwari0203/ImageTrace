"""Analysis engines package."""

from __future__ import annotations

from imagetrace.engines.metadata import METADATA_DISCLAIMER, MetadataReport, inspect_image_metadata
from imagetrace.engines.pipeline import (
    ALL_MODULES,
    AnalysisStorage,
    ModuleOutcome,
    StoredImageInfo,
    UnifiedAnalysisEngine,
    UnifiedAnalysisResult,
)

__all__ = [
    "ALL_MODULES",
    "AnalysisStorage",
    "METADATA_DISCLAIMER",
    "MetadataReport",
    "ModuleOutcome",
    "StoredImageInfo",
    "UnifiedAnalysisEngine",
    "UnifiedAnalysisResult",
    "inspect_image_metadata",
]
