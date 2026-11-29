# ImageTrace AI — Phase-Wise Implementation Plan

## Workspace Audit Findings (2026-11-26)

1. **Workspace Layout**: `c:\Users\91860\ab-xy-z` contains multiple existing projects (`CryptoEarnAI`, `SpaceRPG`, `ThesisForgeAI`, Unity assets). To preserve all existing work untouched, `ImageTraceAI/` is created as a self-contained project directory.
2. **Hardware & GPU**:
   - GPU: `NVIDIA GeForce RTX 3050 Laptop GPU` (4096 MiB VRAM, driver 610.78, CUDA UMD 13.3).
3. **Python & Runtime Blockers Identified**:
   - Default `python` (`Python 3.13.15`) has `torch 2.13.0+cpu` (`cuda: False`).
   - `Python 3.9.1` (`py -3.9`) has `torch 2.8.0+cu126` (`cuda: True` on RTX 3050).
   - **Action**: Build a dedicated project virtual environment `ImageTraceAI/.venv` on Python 3.9 (`--system-site-packages`) so CUDA-enabled `torch 2.8.0+cu126` is available without altering global Python environments. Note that `torchvision`, `opencv-python-headless`, `scikit-image`, `lpips`, `open-clip-torch`, `faiss-cpu`, `mlflow`, `piexif`/`exifread`, and `exiftool` CLI are not yet installed globally and must be pinned cleanly per phase.
   - **Metadata Tooling Blocker (for Phase 5)**: `exiftool` binary is not on `PATH`. Either install ExifTool or use `piexif` / `exifread` / Pillow EXIF tags with explicit `unavailable` reporting when absent.
   - **Frontend Runtime**: Node.js `v24.19.0` and npm `11.17.0` are available for Phase 6.

---

## Milestones & Phases

### Phase 1 — Foundation & Data Pipeline (Current Scope)
- **Files**:
  - `README.md`, `LICENSE`, `.gitignore`, `.env.example`, `pyproject.toml`, `requirements.txt`, `docker-compose.yml` (scaffold)
  - `configs/data.yaml` (plus starter configs `restoration.yaml`, `classifier.yaml`, `localization.yaml`)
  - `datasets/README.md`, `docs/dataset_card.md`, `docs/implementation_plan.md`
  - `src/imagetrace/__init__.py`, `src/imagetrace/config.py`
  - `src/imagetrace/data/validation.py` (signature check, pixel/size limits, bomb protection, safe decode, normalization, SHA-256 source hashing)
  - `src/imagetrace/data/degradations.py` (seeded JPEG compression, resize, crop, Gaussian blur, Gaussian noise, repeated re-encoding, combined pipelines)
  - `src/imagetrace/data/manifest.py` (manifest schema, CSV/JSONL I/O)
  - `src/imagetrace/data/splits.py` (strict `source_id` grouped train/val/test split & zero-leakage verification)
  - `scripts/prepare_manifest.py` (CLI to validate raw permitted images, generate derived variants, split by `source_id`, and emit manifests)
  - `tests/test_validation.py`, `tests/test_degradations.py`, `tests/test_manifest_splits.py`, `tests/test_prepare_manifest.py`
- **Verification**:
  - `.venv\Scripts\python.exe -m pytest tests -v`
  - Run `scripts/prepare_manifest.py` against a small synthetic test directory.

### Phase 2 — Restoration Network (Pending Review)
- **Scope**: 2x super-resolution or JPEG artifact reduction residual CNN + bicubic baseline + optional pretrained Real-ESRGAN comparison (clearly labelled pretrained).
- **Files**: `src/imagetrace/models/restoration/`, `src/imagetrace/training/train_restoration.py`, `src/imagetrace/evaluation/metrics_restoration.py`, `docs/model_cards/restoration_cnn.md`.
- **Verification**: Unit/shape tests, training on 224–256px patches (4GB VRAM budget, AMP), PSNR/SSIM/LPIPS comparison vs bicubic saved to `reports/`.

### Phase 3 — Manipulation Classifier (Pending Review)
- **Scope**: Fine-tuned `ResNet18` (with frozen backbone warm-up, class-aware weighting, calibrated confidence / inconclusive threshold); `EfficientNet-B0` comparison after ResNet18 baseline is reproducible.
- **Files**: `src/imagetrace/models/classifier/`, `src/imagetrace/training/train_classifier.py`, `src/imagetrace/evaluation/metrics_classifier.py`, `docs/model_cards/classifier_resnet18.md`.
- **Verification**: Precision, recall, F1, ROC-AUC, confusion matrix on source-separated test split.

### Phase 4 — Tampering Localization (Pending Review)
- **Scope**: Compact U-Net trained exclusively on datasets with verified pixel-level masks; BCE + Dice loss; heatmap overlays labelled as suspected regions.
- **Files**: `src/imagetrace/models/localization/`, `src/imagetrace/training/train_localization.py`, `src/imagetrace/evaluation/metrics_localization.py`, `docs/model_cards/localization_unet.md`.
- **Verification**: Image-mask alignment tests, Dice & IoU evaluation on held-out test masks.

### Phase 5 — Source Retrieval & Metadata Intelligence (Pending Review)
- **Scope**: OpenCLIP embeddings + FAISS local reference index (Top-1, Top-5, MRR on transformed queries); EXIF & technical metadata extraction with explicit `null`/`unavailable` for stripped fields.
- **Files**: `src/imagetrace/retrieval/`, `src/imagetrace/engines/metadata.py`, `docs/model_cards/source_retrieval.md`.
- **Verification**: Retrieval Top-k / MRR benchmark + present/absent EXIF tests.

### Phase 6 — FastAPI Backend, React Dashboard & Reporting (Pending Review)
- **Scope**: Versioned `/api/v1` endpoints, Pydantic schemas, UUID storage, local job manager, partial failure handling, structured JSON/PDF report export, and React + TypeScript pages (`Overview`, `New Investigation`, `Investigation Results`, `Restoration Lab`, `Forensic Lab`, `Source Matches`, `Metadata Explorer`, `Reports`).
- **Verification**: FastAPI `TestClient` tests (valid/invalid/corrupt/oversized/missing ID/partial failure/deletion) + Vitest/Playwright frontend tests.

### Phase 7 — Full Verification, Documentation & Release (Pending Review)
- **Scope**: End-to-end integration tests, regression checks, complete `README.md`, `architecture.md`, `experiments.md`, `api.md`, `limitations.md`, and milestone release tagging (`v1.0-demo`) after all acceptance gates pass.
