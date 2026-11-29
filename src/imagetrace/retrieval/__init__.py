"""Visual similarity and local source retrieval package."""

from __future__ import annotations

from imagetrace.retrieval.index import (
    RETRIEVAL_DISCLAIMER,
    LocalRetrievalIndex,
    OpenCLIPEmbedder,
    ReferenceItem,
    RetrievalCandidate,
    RetrievalResponse,
    evaluate_retrieval_on_transformed_queries,
    register_retrieval_index,
)

__all__ = [
    "LocalRetrievalIndex",
    "OpenCLIPEmbedder",
    "RETRIEVAL_DISCLAIMER",
    "ReferenceItem",
    "RetrievalCandidate",
    "RetrievalResponse",
    "evaluate_retrieval_on_transformed_queries",
    "register_retrieval_index",
]
