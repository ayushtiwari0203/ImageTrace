# Workspace Migration Report (ImageTrace AI -> MTM111)

**Migration Date:** 2026-11-29  
**Original Project Location:** `c:\Users\91860\ab-xy-z\ImageTraceAI` (preserved intact until user chooses to archive/remove)  
**New Project Location:** `%USERPROFILE%\Desktop\4vu5h\MTM111\`  

---

## 1. Files Migrated & Reorganized

- **Core Source, Backend, Frontend, Configs, Scripts, Docs, Tests**: Copied cleanly via `robocopy` (`src/`, `backend/`, `frontend/src/`, `configs/`, `scripts/`, `docs/`, `tests/`, `README.md`, `LICENSE`, `pyproject.toml`, `requirements.txt`, `docker-compose.yml`, `.env.example`).
- **Datasets & Trained Weights (Local-Only)**: Copied `datasets/raw/` (60 DIV2K + 1,914 forensic images + 914 masks), `datasets/manifests/`, `models/` (`residual_sr_2x_v1.0.0.pt`, `resnet18_forensic_v1.0.0.pt`, `compact_unet_v1.0.0.pt`, `resnet18_unet_v1.1.0.pt`, `reference.faiss`, `registry.json`, `experiments.jsonl`), and `reports/` evaluation JSONs.
- **Cleanly Rebuilt in `MTM111`**:
  - Created fresh `.venv/` on Python 3.9.1 with `torch 2.8.0+cu126` & `torchvision 0.23.0+cu126` via `scripts/setup_windows.ps1`.
  - Installed `frontend/node_modules/` cleanly via `npm ci`.
- **New Repository Organization & Windows Launch Files**:
  - `.gitattributes`, updated `.gitignore`, `CONTRIBUTING.md`, `frontend/README.md`
  - `artifacts/README.md` & `experiments/README.md`
  - `.github/workflows/tests.yml` (CPU-only CI), `.github/ISSUE_TEMPLATE/`, `.github/pull_request_template.md`
  - `scripts/setup_windows.ps1`, `scripts/run_backend.ps1`, `scripts/run_frontend.ps1`, `scripts/run_all.ps1`, `scripts/verify_environment.py`, `scripts/validate_dataset.py`

## 2. Files Excluded from Git (`.gitignore`)

- `.venv/`, `frontend/node_modules/`, `frontend/dist/`, `__pycache__/`, `.pytest_cache/`, `*.egg-info/`
- `.env`, `.env.*`, `*.pem`, `*.key` (only `.env.example` is tracked)
- `datasets/raw/`, `datasets/downloads/`, `storage/`, `artifacts/*` (except `README.md`/`.gitkeep`), `reports/*.pdf`
- Binary checkpoints & vector indexes: `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.safetensors`, `*.faiss`, `*.index` (lightweight JSON metadata `registry.json`, `experiments.jsonl`, `reference_metadata.json` remain tracked)

## 3. Configuration & Path Portability Updates

- Added `get_project_root()` and `resolve_configured_dir()` in `src/imagetrace/config.py`.
- Updated `AnalysisStorage` in `src/imagetrace/engines/pipeline.py` to honor `IMAGETRACE_UPLOAD_DIR`, `IMAGETRACE_PREVIEW_DIR`, `IMAGETRACE_DERIVED_DIR`, `IMAGETRACE_ANALYSES_DIR`, and `IMAGETRACE_REPORT_DIR` relative to the resolved project root.
- Removed stale `ab-xy-z` / `ImageTraceAI` path references in documentation.

## 4. Git History Status

- Neither the source directory nor `Desktop\4vu5h` contained an existing `.git` directory.
- Initialized a fresh Git repository directly at `MTM111\.git` (`main` branch) with **no remote configured** and **no push performed**.

## 5. Post-Migration Validation Results (All Executed Inside `MTM111`)

| Check | Command | Result |
|---|---|---|
| Environment & CUDA Verification | `.\scripts\setup_windows.ps1` / `verify_environment.py` | **PASSED** (`missing: []`, `CUDA: True` on RTX 3050, all 4 models `ready`) |
| Dataset Leakage Check | `.\.venv\Scripts\python.exe scripts\validate_dataset.py` | **PASSED** (`div2k_restoration`: 60, `forensic_combined`: 1,914, `source_leakage: false`) |
| Python Unit & API Tests | `.\.venv\Scripts\python.exe -m pytest tests -v` | **27 passed in 19.84s** |
| Live 5-Module CUDA E2E Test | `.\.venv\Scripts\python.exe scripts\verify_e2e.py` | **PASSED** (`8,934.74 ms`, all 5 modules, JSON/PDF export, deletion verified) |
| Live FastAPI Startup Check | `uvicorn backend.app.main:app --port 8011` + `GET /api/v1/health` | **PASSED** (`status: "ok"`, all 4 models `ready`, manifests loaded) |
| Frontend Build & Tests | `cd frontend && npm run build && npm test` | **PASSED** (`vite build` 587 ms; `vitest` 1 passed in 2.98 s) |

## 6. Remaining Notes

- Original workspace at `c:\Users\91860\ab-xy-z\ImageTraceAI` was left intact as requested until you review and decide whether to remove it.
- No GitHub remote has been added or pushed; exact push commands are provided in the handoff summary.
