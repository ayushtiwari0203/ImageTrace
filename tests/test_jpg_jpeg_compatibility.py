"""Comprehensive JPG and JPEG compatibility tests across validation, API, preprocessing, and inference."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import piexif
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import create_app
from imagetrace.config import ValidationConfig
from imagetrace.data.validation import (
    ImageValidationError,
    normalize_image,
    normalize_mime_type,
    normalize_upload_extension,
    validate_and_decode_image,
)
from imagetrace.models.classifier.inference import preprocess_for_classifier


def _jpeg_bytes(width: int = 128, height: int = 96, with_exif: bool = True) -> bytes:
    y, x = np.mgrid[0:height, 0:width]
    arr = np.stack(
        [
            (x * 2) % 256,
            (y * 3) % 256,
            ((x + y) * 2) % 256,
        ],
        axis=-1,
    ).astype(np.uint8)
    buf = io.BytesIO()
    if with_exif:
        exif_dict = {
            "0th": {piexif.ImageIFD.Make: b"Nikon", piexif.ImageIFD.Model: b"Z6"},
            "Exif": {piexif.ExifIFD.DateTimeOriginal: b"2026:03:10 14:20:00"},
        }
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90, exif=piexif.dump(exif_dict))
    else:
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.mark.parametrize(
    "filename,content_type",
    [
        ("photo.jpg", "image/jpeg"),
        ("photo.jpeg", "image/jpeg"),
        ("PHOTO.JPG", "image/jpg"),
        ("PHOTO.JPEG", "image/jpeg"),
        ("Photo.Jpg", "image/pjpeg"),
        ("Photo.Jpeg", "application/octet-stream"),
    ],
)
def test_upload_and_preview_for_all_jpg_jpeg_variants(
    tmp_path: Path, filename: str, content_type: str
) -> None:
    app = create_app(project_root=tmp_path)
    client = TestClient(app)
    payload = _jpeg_bytes(128, 96)

    up = client.post(
        "/api/v1/images/upload",
        files={"file": (filename, payload, content_type)},
    )
    assert up.status_code == 200, up.text
    body = up.json()
    assert body["original_filename"] == filename
    assert body["detected_format"] == "JPEG"
    assert body["mime_type"] == "image/jpeg"
    assert body["width"] == 128
    assert body["height"] == 96

    preview = client.get(body["preview_url"])
    assert preview.status_code == 200
    assert preview.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Verify original file was preserved immutably without recompression
    orig_path = app.state.storage.get_original_path(body["image_id"])
    assert orig_path.read_bytes() == payload


def test_reject_invalid_renamed_corrupt_empty_unsupported_oversized_and_large_dims(tmp_path: Path) -> None:
    app = create_app(
        project_root=tmp_path,
        validation_config=ValidationConfig(max_file_bytes=50_000, max_image_pixels=40_000),
    )
    client = TestClient(app)

    # Non-image renamed to .jpg
    bad_jpg = client.post("/api/v1/images/upload", files={"file": ("fake.jpg", b"not jpeg content", "image/jpeg")})
    assert bad_jpg.status_code == 400
    assert bad_jpg.json()["detail"]["code"] == "unsupported_signature"

    # Corrupted truncated JPEG
    raw_jpg = _jpeg_bytes(128, 96)
    corrupt = client.post("/api/v1/images/upload", files={"file": ("broken.jpeg", raw_jpg[:30], "image/jpeg")})
    assert corrupt.status_code == 400
    assert corrupt.json()["detail"]["code"] == "corrupt_image"

    # Empty .jpg file
    empty = client.post("/api/v1/images/upload", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert empty.status_code == 400
    assert empty.json()["detail"]["code"] == "empty_file"

    # Unsupported extension even with JPEG bytes
    bad_ext = client.post("/api/v1/images/upload", files={"file": ("photo.gif", raw_jpg, "image/gif")})
    assert bad_ext.status_code == 400
    assert bad_ext.json()["detail"]["code"] == "unsupported_extension"

    # Oversized file (> 50 KB)
    big = client.post("/api/v1/images/upload", files={"file": ("huge.jpg", b"\xff\xd8\xff" + b"0" * 55_000, "image/jpeg")})
    assert big.status_code == 413

    # Excessive pixel dimensions (> 40,000 pixels)
    large_dim_bytes = _jpeg_bytes(300, 200, with_exif=False)
    assert len(large_dim_bytes) < 50_000
    too_many_px = client.post("/api/v1/images/upload", files={"file": ("dense.jpg", large_dim_bytes, "image/jpeg")})
    assert too_many_px.status_code == 400
    assert too_many_px.json()["detail"]["code"] == "decompression_bomb"


def test_jpg_and_jpeg_preprocessing_and_full_real_model_inference(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_bytes = _jpeg_bytes(160, 160, with_exif=True)

    for ext in (".jpg", ".jpeg"):
        p = tmp_path / f"sample{ext}"
        p.write_bytes(raw_bytes)
        decoded = validate_and_decode_image(p)
        assert decoded.detected_format == "JPEG"
        assert decoded.mime_type == "image/jpeg"

        normed = normalize_image(decoded.image_rgb)
        assert normed.shape == (160, 160, 3) and normed.dtype == np.float32
        cls_tensor = preprocess_for_classifier(decoded.image_rgb)
        assert tuple(cls_tensor.shape) == (1, 3, 224, 224)

    # Full real-checkpoint inference check using project_root models if present
    from imagetrace.engines.pipeline import AnalysisStorage, UnifiedAnalysisEngine

    # Point storage to tmp_path so tests never pollute project storage
    engine = UnifiedAnalysisEngine(project_root, storage=AnalysisStorage(tmp_path))
    for fname in ("case_test.jpg", "case_test.jpeg"):
        info = engine.storage.store_upload(raw_bytes, fname, content_type="image/jpeg")
        res = engine.run_analysis(
            info.image_id,
            modules=["metadata", "classification", "localization", "retrieval", "restoration"],
        )
        assert res.input_image["mime_type"] == "image/jpeg"
        assert res.modules["metadata"].status == "completed"
        assert res.modules["metadata"].findings["camera_make"] == "Nikon"
        assert res.modules["restoration"].status == "completed"
        if (project_root / "models" / "classification" / "resnet18_forensic_v1.0.0.pt").is_file():
            assert res.modules["classification"].status == "completed"
            assert res.modules["localization"].status == "completed"
            assert res.modules["retrieval"].status == "completed"


def test_extension_and_mime_normalization_helpers() -> None:
    assert normalize_upload_extension("IMAGE.JPG") == ".jpg"
    assert normalize_upload_extension("image.Jpeg") == ".jpeg"
    assert normalize_mime_type("JPG") == "image/jpeg"
    assert normalize_mime_type("MPO") == "image/jpeg"
    with pytest.raises(ImageValidationError):
        normalize_upload_extension("archive.zip")
