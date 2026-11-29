"""API and unified pipeline integration tests covering upload, analysis, failure modes, reports, and deletion."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import create_app
from imagetrace.config import ValidationConfig


def _png_bytes(width: int = 96, height: int = 96) -> bytes:
    arr = np.random.default_rng(42).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_api_upload_validation_analysis_report_and_deletion(tmp_path: Path) -> None:
    app = create_app(
        project_root=tmp_path,
        validation_config=ValidationConfig(max_file_bytes=2_000_000, max_image_pixels=1_000_000),
    )
    client = TestClient(app)

    # 1. Health & models check
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # 2. Invalid / spoofed upload
    bad = client.post("/api/v1/images/upload", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
    assert bad.status_code == 400
    assert bad.json()["detail"]["code"] == "unsupported_signature"

    # 3. Oversized upload (> 2MB limit)
    huge = client.post("/api/v1/images/upload", files={"file": ("big.png", b"x" * 2_100_000, "image/png")})
    assert huge.status_code == 413

    # 4. Valid upload
    up = client.post("/api/v1/images/upload", files={"file": ("sample.png", _png_bytes(), "image/png")})
    assert up.status_code == 200
    image_id = up.json()["image_id"]

    # Preview works
    prev = client.get(f"/api/v1/images/{image_id}/preview")
    assert prev.status_code == 200

    # 5. Run full analysis via background job (untrained models -> graceful model_unavailable + completed metadata/bicubic)
    job_res = client.post(
        "/api/v1/analyze",
        json={"image_id": image_id, "modules": ["metadata", "classification", "localization", "retrieval", "restoration"]},
    )
    assert job_res.status_code == 200
    job_id = job_res.json()["job_id"]

    analysis_id = None
    for _ in range(40):
        poll = client.get(f"/api/v1/jobs/{job_id}").json()
        if poll["status"] in {"completed", "partial", "failed"}:
            analysis_id = poll["analysis_id"]
            break
        time.sleep(0.05)

    assert analysis_id is not None
    res = client.get(f"/api/v1/results/{analysis_id}").json()
    assert res["overall_status"] == "partial"
    assert res["modules"]["metadata"]["status"] == "completed"
    assert res["modules"]["restoration"]["status"] == "completed"
    assert res["modules"]["classification"]["status"] == "model_unavailable"

    # 6. Export JSON and PDF reports
    rep_json = client.get(f"/api/v1/report/{analysis_id}?format=json")
    assert rep_json.status_code == 200
    assert rep_json.json()["analysis_id"] == analysis_id

    rep_pdf = client.get(f"/api/v1/report/{analysis_id}?format=pdf")
    assert rep_pdf.status_code == 200
    assert rep_pdf.content[:4] == b"%PDF"

    # 7. Missing ID returns 404
    assert client.get("/api/v1/results/00000000-0000-0000-0000-000000000000").status_code == 404

    # 8. User-controlled deletion cleans up upload, preview, and analysis
    deleted = client.delete(f"/api/v1/images/{image_id}")
    assert deleted.status_code == 200
    assert analysis_id in deleted.json()["deleted_analyses"]
    assert client.get(f"/api/v1/results/{analysis_id}").status_code == 404
