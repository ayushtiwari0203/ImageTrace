# ImageTrace AI — API Reference (`/api/v1`)

All routes are served under `/api/v1` using typed Pydantic v2 schemas. No server filesystem paths are ever accepted or exposed.

| Method & Route | Purpose | Key Request / Query | Key Response Fields |
|---|---|---|---|
| `GET /api/v1/health` | Backend health, GPU/VRAM telemetry, model & dataset status | — | `status`, `version`, `hardware`, `models`, `dataset_manifests` |
| `POST /api/v1/images/upload` | Validate extension, MIME hint, magic bytes, dimensions, and store immutable upload (`JPG`, `JPEG`, `PNG`, `WEBP`) | Multipart `file` | `image_id`, `detected_format`, `mime_type`, `width`, `height`, `sha256`, `preview_url` |
| `GET /api/v1/images/{image_id}/preview` | Retrieve safe RGB PNG preview | Path `image_id` (UUID) | `image/png` |
| `DELETE /api/v1/images/{image_id}` | Delete upload, preview, linked analyses, derived outputs & PDFs | Path `image_id` (UUID) | `deleted_image_id`, `deleted_analyses` |
| `POST /api/v1/analyze` | Enqueue non-blocking background investigation job | `{ image_id, modules[], top_k }` | `job_id`, `status`, `module_statuses` |
| `GET /api/v1/jobs/{job_id}` | Poll job progress & per-module status | Path `job_id` | `status`, `module_statuses`, `analysis_id` |
| `POST /api/v1/jobs/{job_id}/cancel` | Cancel queued or running job | Path `job_id` | `status` |
| `GET /api/v1/results/{analysis_id}` | Retrieve full `UnifiedAnalysisResult` | Path `analysis_id` | `overall_status`, `input_image`, `modules`, `observations_vs_estimates_notice` |
| `GET /api/v1/analyses` | List recent persisted analyses | `?limit=20` | `count`, `analyses[]` |
| `POST /api/v1/restore` | Run 2x restoration module on `image_id` | `{ image_id }` | `analysis_id`, `result` |
| `POST /api/v1/detect` | Run manipulation classification on `image_id` | `{ image_id }` | `analysis_id`, `result` |
| `POST /api/v1/localize` | Run tampering localization on `image_id` | `{ image_id }` | `analysis_id`, `result` |
| `POST /api/v1/source-search` | Run local FAISS retrieval on `image_id` | `{ image_id, top_k }` | `analysis_id`, `result` |
| `GET /api/v1/metadata/{image_id}` | Direct EXIF & container inspection | `?include_gps=true` | `MetadataReport` |
| `GET /api/v1/report/{analysis_id}` | Export consolidated JSON or PDF report | `?format=json\|pdf&include_gps=false` | JSON payload or `application/pdf` |
| `GET /api/v1/artifacts/{analysis_id}/{artifact_name}` | Download derived restoration/heatmap PNG | Path UUID + filename | `image/png` |
| `GET /api/v1/reference-image/{ref_id}` | Serve indexed local reference candidate image | Path `ref_id` | Image file |
| `GET /api/v1/models` | List SHA-256-verified models and test metrics | — | `hardware`, `models[]` |
| `GET /api/v1/experiments` | List recorded training & evaluation runs | — | `count`, `experiments[]` |
| `GET /api/v1/datasets` | List dataset manifest summaries | — | `datasets` |
