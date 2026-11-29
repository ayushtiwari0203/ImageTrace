# ImageTrace AI — System Architecture

## 1. High-Level Components

```text
+-------------------------------------------------------------------+
|                   React + TypeScript Frontend                     |
| Overview | New Investigation | Results | Restoration | Forensics  |
| Source Matches | Metadata | Model Center | Experiments | Reports  |
+----------------------------------+--------------------------------+
                                   | HTTP/JSON + Multipart (/api/v1)
+----------------------------------v--------------------------------+
|                       FastAPI Backend                             |
|  Routes (/api/v1/*)  |  LocalJobManager  |  AnalysisStorage       |
+----------------------------------+--------------------------------+
                                   |
+----------------------------------v--------------------------------+
|                  UnifiedAnalysisEngine (src/imagetrace)           |
|  - Validation & SHA-256 Hashing  - Metadata Engine (piexif/PIL)   |
|  - 2x ResidualSRNet + Bicubic    - ResNet18 Classifier            |
|  - CompactUNet Localization      - OpenCLIP + FAISS Retrieval     |
|  - ModelRegistry (SHA-256)       - JSON & ReportLab PDF Builder   |
+-------------------------------------------------------------------+
```

## 2. Data Flow & Immutability Boundary

1. **Upload (`POST /api/v1/images/upload`)**:
   - Raw bytes are checked against `max_file_bytes` (default 20 MiB), magic-byte signatures (`JPEG`, `PNG`, `WEBP`), header dimensions, and `max_image_pixels` (25 MP).
   - Validated originals are stored immutably under `storage/uploads/<uuid>.<ext>` alongside `.meta.json`.
   - A separate RGB PNG preview is written to `storage/previews/<uuid>_preview.png`.
2. **Orchestration (`POST /api/v1/analyze` -> `LocalJobManager`)**:
   - Runs selected modules sequentially on a single GPU worker thread so 4 GB VRAM is never oversubscribed.
   - Each module checks `ModelRegistry.verify_entry(...)` (verifying checkpoint presence and SHA-256 hash) before loading weights.
   - Module failure or missing checkpoints yield explicit `failed` or `model_unavailable` module outcomes without erasing successful modules (`overall_status = "partial"`).
3. **Derived Artifacts & Reports**:
   - Generated images (`restored_bicubic_2x.png`, `restored_cnn_2x.png`, `localization_heatmap.png`, `localization_overlay.png`) are written to `storage/derived/<analysis_id>/` and served exclusively via UUID-keyed `/api/v1/artifacts/{analysis_id}/{artifact_name}` routes.
   - Structured JSON and PDF reports explicitly separate direct file observations from statistical model predictions and AI-estimated pixel synthesis.
