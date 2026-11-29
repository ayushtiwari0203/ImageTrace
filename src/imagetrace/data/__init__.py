"""Phase 1 data validation, degradation generation, manifests, and source splits."""

from __future__ import annotations

from imagetrace.data.audit import (
    DatasetValidationReport,
    DuplicateGroup,
    RejectedFileEntry,
    audit_image_directory,
    compute_dhash,
)
from imagetrace.data.degradations import (
    FORWARDED_PRESETS,
    DegradationResult,
    ForwardedImageSimulator,
    apply_combined_degradations,
    apply_crop,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_repeated_reencoding,
    apply_resize_roundtrip,
    save_derived_image,
)
from imagetrace.data.manifest import (
    ManifestRecord,
    read_manifest_csv,
    read_manifest_jsonl,
    write_manifest_csv,
    write_manifest_jsonl,
)
from imagetrace.data.splits import (
    assign_source_group_splits,
    build_split_summary,
    verify_no_source_leakage,
)
from imagetrace.data.validation import (
    ALLOWED_UPLOAD_EXTENSIONS,
    ALLOWED_UPLOAD_MIME_TYPES,
    FORMAT_TO_MIME,
    ImageValidationError,
    ValidatedImage,
    compute_file_sha256,
    denormalize_image,
    detect_image_signature,
    normalize_image,
    normalize_mime_type,
    normalize_upload_extension,
    validate_and_decode_image,
)

__all__ = [
    "ALLOWED_UPLOAD_EXTENSIONS",
    "ALLOWED_UPLOAD_MIME_TYPES",
    "DatasetValidationReport",
    "DegradationResult",
    "DuplicateGroup",
    "FORMAT_TO_MIME",
    "FORWARDED_PRESETS",
    "ForwardedImageSimulator",
    "ImageValidationError",
    "ManifestRecord",
    "RejectedFileEntry",
    "ValidatedImage",
    "apply_combined_degradations",
    "apply_crop",
    "apply_gaussian_blur",
    "apply_gaussian_noise",
    "apply_jpeg_compression",
    "apply_repeated_reencoding",
    "apply_resize_roundtrip",
    "assign_source_group_splits",
    "audit_image_directory",
    "build_split_summary",
    "compute_dhash",
    "compute_file_sha256",
    "denormalize_image",
    "detect_image_signature",
    "normalize_image",
    "normalize_mime_type",
    "normalize_upload_extension",
    "read_manifest_csv",
    "read_manifest_jsonl",
    "save_derived_image",
    "validate_and_decode_image",
    "verify_no_source_leakage",
    "write_manifest_csv",
    "write_manifest_jsonl",
]
