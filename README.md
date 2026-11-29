# ImageTrace AI (`MTM111`)

**ImageTrace AI** is a reproducible, deep-learning-heavy web application for **2× image restoration estimation**, **manipulation classification**, **pixel-level tampering localization**, **local visual similarity & source retrieval**, and **EXIF/technical metadata inspection**, optimized for a **4 GB VRAM NVIDIA RTX 3050 Laptop GPU** with automatic CPU fallback.

---

## Features & Verified Models

| Capability | Model / Engine | Dataset & Source-Split | Held-Out Test Evaluation |
|---|---|---|---|
| **2× Super-Resolution** | `ResidualSRNet v1.0.0` vs. Bicubic Baseline | `DIV2K_HR_subset_60` (42/9/9) | **PSNR `28.9780 dB`** (Bicubic `28.5546 dB`), **SSIM `0.8921`**, **LPIPS `0.1584`** |
| **Manipulation Classification** | `ResNet18 v1.0.0` (with inconclusive band) | `forensic_combined_v1` (1,340/287/287) | **Accuracy `0.8362`**, **F1 `0.8327`**, **ROC-AUC `0.9107`** |
| **Tampering Localization** | `ResNet18UNet v1.1.0` (aligned masks only) | `forensic_combined_masks_v1` (636/139/139) | **Dice `0.2570`**, **IoU `0.1926`**, **Pixel Recall `0.4354`** |
| **Source Retrieval** | `OpenCLIP ViT-B-32` + `FAISS IndexFlatIP` | `300` clean local refs (`40` forwarded queries) | **Top-1 `1.0000`**, **Top-5 `1.0000`**, **MRR `1.0000`** |
| **Metadata Intelligence** | `piexif` + Pillow container parser | Present & stripped EXIF tests | Explicit `unavailable` reporting; GPS redacted in reports by default |

---

## Architecture Overview

- **`src/imagetrace/`**: Core ML pipelines (`data/`, `models/`, `training/`, `evaluation/`, `retrieval/`, `engines/`, `reporting/`, `config.py`).
- **`backend/`**: Versioned FastAPI `/api/v1` service (`app/main.py`, `app/api/v1/routes.py`, `app/services/job_manager.py`, `app/schemas/api.py`) with non-blocking background jobs and SHA-256 checkpoint verification.
- **`frontend/`**: Responsive React 18 + TypeScript + Vite workbench (`Overview`, `New Investigation`, `Investigation Results`, `Restoration Lab`, `Forensic Lab`, `Source Matches`, `Metadata Explorer`, `Model Center`, `Experiment Center`, `Reports`).
- **`configs/`**: External YAML configurations (`data.yaml`, `restoration.yaml`, `classifier.yaml`, `localization.yaml`).
- **`datasets/`, `models/`, `reports/`**: Provenance manifests, local trained checkpoints/FAISS index (excluded from Git binaries), and evaluation summaries.

See [docs/architecture.md](docs/architecture.md) and [docs/api.md](docs/api.md).

---

## Technology Stack

- **ML & CV**: Python 3.9+, PyTorch (`2.8.0+cu126` CUDA / CPU fallback), Torchvision, OpenCV, Pillow, scikit-image, LPIPS, OpenCLIP, FAISS, piexif
- **Backend**: FastAPI, Uvicorn, Pydantic v2, ReportLab
- **Frontend**: React 18, TypeScript, Vite, Vitest, Testing Library

---

## Installation & Windows Startup

### Automated Windows Setup (from `MTM111/` root)

```powershell
.\scripts\setup_windows.ps1
```

This creates `.venv`, installs dependencies from `requirements.txt` (authoritative Python dependency specification), installs `imagetrace` in editable mode, installs `frontend` npm dependencies, and runs `scripts/verify_environment.py`.

> **CPU-Only / Cross-Platform Note**: On machines without CUDA, install CPU wheels for `torch` and `torchvision` (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`) and all other packages from `requirements.txt`.

### Launch Backend & Frontend Together

```powershell
.\scripts\run_all.ps1
```

Or launch individually:

```powershell
.\scripts\run_backend.ps1
.\scripts\run_frontend.ps1
```

- **Web UI**: `http://localhost:5173`
- **API Docs**: `http://127.0.0.1:8000/docs`

---

## Dataset Setup, Training, Inference & Testing

### 1. Dataset Preparation & Validation

```powershell
.\.venv\Scripts\python.exe scripts\download_datasets.py --only all --div2k-count 60 --shards 2
.\.venv\Scripts\python.exe scripts\validate_dataset.py
```

### 2. Model Training (One GPU Job at a Time on 4 GB VRAM)

```powershell
.\.venv\Scripts\python.exe src\imagetrace\training\train_restoration.py --epochs 20 --batch-size 8 --version 1.0.0
.\.venv\Scripts\python.exe src\imagetrace\training\train_classifier.py --backbone resnet18 --epochs 10 --batch-size 16 --version 1.0.0
.\.venv\Scripts\python.exe src\imagetrace\training\train_localization.py --architecture resnet18_unet --epochs 15 --batch-size 8 --version 1.1.0
.\.venv\Scripts\python.exe scripts\build_retrieval_index.py
```

### 3. Inference & End-to-End Verification

Upload any **JPG, JPEG, PNG, or WebP** image (case-insensitive extensions `.jpg` / `.jpeg` normalized to `image/jpeg`) through the web UI **New Investigation** page, or run the live 5-module API verification:

```powershell
.\.venv\Scripts\python.exe scripts\verify_e2e.py
```

### 4. Automated Tests

```powershell
# Python unit, model & FastAPI integration tests
.\.venv\Scripts\python.exe -m pytest tests -v

# Frontend TypeScript build & Vitest tests
Set-Location frontend
npm run build
npm test
```

---

## Screenshots

- `[Placeholder: Dashboard Overview & Hardware Telemetry]`
- `[Placeholder: Restoration Lab Before/After Slider]`
- `[Placeholder: Forensic Lab Probability Bars & Localization Heatmap Overlay]`
- `[Placeholder: Source Matches & Metadata Explorer]`

---

## Limitations & Responsible Use

1. **Restoration Is an Estimate**: 2× super-resolution synthesizes plausible textures and never guarantees exact recovery of lost pixels.
2. **Irrecoverable Metadata**: Stripped EXIF/GPS/timestamp tags cannot be reconstructed and are explicitly marked unavailable.
3. **Not Legal Proof**: Classification probabilities and localization heatmaps are preliminary technical indicators, not legal proof.
4. **Local-Only Retrieval**: Source search queries only the local indexed reference collection, not the public internet.
5. **Out of Scope**: Face recognition, identity attribution, and external image uploads are excluded.

See [docs/limitations.md](docs/limitations.md) and [docs/security_privacy.md](docs/security_privacy.md).

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and `.github/pull_request_template.md`.
