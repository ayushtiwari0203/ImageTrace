"""End-to-end verification using real trained checkpoints, FAISS index, and FastAPI TestClient."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient

from backend.app.main import create_app
from imagetrace.data.manifest import read_manifest_jsonl


def run_e2e(project_root: Path) -> dict:
    root = Path(project_root).resolve()
    app = create_app(project_root=root)
    client = TestClient(app)

    # 1. Health & registry verification
    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok"
    for mid, status in health["models"].items():
        assert status == "ready", f"Expected model '{mid}' to be ready, got '{status}'"

    # 2. Pick a real unseen test image from forensic_combined test split
    test_recs = [
        r
        for r in read_manifest_jsonl(root / "datasets" / "manifests" / "forensic_combined" / "dataset_manifest.jsonl")
        if r.split == "test" and r.parameters.get("label") == 1
    ]
    assert test_recs, "No test tampered record found."
    sample_path = root / test_recs[0].relative_path
    sample_bytes = sample_path.read_bytes()

    # 3. Upload image
    up = client.post("/api/v1/images/upload", files={"file": (sample_path.name, sample_bytes, "image/png")})
    assert up.status_code == 200, up.text
    image_id = up.json()["image_id"]

    # 4. Run full 5-module investigation via background job
    job_res = client.post(
        "/api/v1/analyze",
        json={
            "image_id": image_id,
            "modules": ["metadata", "classification", "localization", "retrieval", "restoration"],
            "top_k": 5,
        },
    )
    assert job_res.status_code == 200, job_res.text
    job_id = job_res.json()["job_id"]

    analysis_id = None
    for _ in range(120):
        poll = client.get(f"/api/v1/jobs/{job_id}").json()
        if poll["status"] in {"completed", "partial", "failed"}:
            analysis_id = poll["analysis_id"]
            break
        time.sleep(0.25)

    assert analysis_id is not None, "Job did not complete in time."
    result = client.get(f"/api/v1/results/{analysis_id}").json()
    assert result["overall_status"] == "completed", json.dumps(result, indent=2)

    for mod in ("metadata", "classification", "localization", "retrieval", "restoration"):
        assert result["modules"][mod]["status"] == "completed", f"Module {mod} failed: {result['modules'][mod]}"

    # 5. Verify generated artifacts are downloadable
    cnn_url = result["modules"]["restoration"]["output_references"]["cnn_url"]
    overlay_url = result["modules"]["localization"]["output_references"]["overlay_url"]
    assert client.get(cnn_url).status_code == 200
    assert client.get(overlay_url).status_code == 200

    # 6. Export JSON and PDF reports
    rep_json = client.get(f"/api/v1/report/{analysis_id}?format=json")
    assert rep_json.status_code == 200
    rep_pdf = client.get(f"/api/v1/report/{analysis_id}?format=pdf")
    assert rep_pdf.status_code == 200 and rep_pdf.content[:4] == b"%PDF"

    # 7. Clean up uploaded test image & artifacts via DELETE endpoint
    deleted = client.delete(f"/api/v1/images/{image_id}")
    assert deleted.status_code == 200
    assert analysis_id in deleted.json()["deleted_analyses"]

    return {
        "e2e_status": "PASSED",
        "tested_image": test_recs[0].relative_path,
        "models_ready": health["models"],
        "classification_findings": result["modules"]["classification"]["findings"],
        "localization_findings": {
            "suspected_area_ratio": result["modules"]["localization"]["findings"]["suspected_area_ratio"],
            "max_probability": result["modules"]["localization"]["findings"]["max_probability"],
        },
        "retrieval_top1": result["modules"]["retrieval"]["findings"]["candidates"][0],
        "restoration_findings": result["modules"]["restoration"]["findings"],
        "total_duration_ms": result["total_duration_ms"],
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = run_e2e(root)
    print(json.dumps(out, indent=2))
    sys.exit(0)
