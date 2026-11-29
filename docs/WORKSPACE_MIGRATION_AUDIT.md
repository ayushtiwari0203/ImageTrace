# Workspace Migration Audit (ImageTrace AI -> MTM111)

**Audit Date:** 2026-11-29  
**Source Directory:** `c:\Users\91860\ab-xy-z\ImageTraceAI`  
**Destination Directory:** `%USERPROFILE%\Desktop\4vu5h\MTM111\`  

## 1. Existing Workspace Discovery

- **Source State**: Self-contained ImageTrace AI project built through Phases 1–11 (data pipeline, 2× `ResidualSRNet` restoration, `ResNet18` manipulation classifier, `ResNet18UNet` tampering localization, `OpenCLIP + FAISS` retrieval, `piexif` metadata inspection, unified orchestration engine, FastAPI `/api/v1` backend, and React + TypeScript frontend).
- **Destination Parent (`Desktop\4vu5h`)**: Already existed with unrelated sibling folders (`MTH505 AbXyZ`, `MTM404 MuSiXvEiL`, `MTM606 ThesisForge`, `MTM777`, `MTM808`, `MTM909`), all left completely untouched. `MTM111` did not exist prior to migration.
- **Git Status**: Neither `c:\Users\91860\ab-xy-z\ImageTraceAI` nor `Desktop\4vu5h` contained a `.git` directory. No prior Git history existed to overwrite or nest; a fresh single-root Git repository is initialized directly at `MTM111\.git`.
- **Secrets Audit**: Zero `.env`, `.pem`, or `.key` secret files existed in the project; only `.env.example` with safe placeholder values existed.

## 2. Inventory & Large Artifact Classification

| Category | Path | Disposition | Git Tracking |
|---|---|---|---|
| Core ML & Engines | `src/imagetrace/` | Copied intact | Tracked |
| FastAPI Backend | `backend/` | Copied intact | Tracked |
| React + TS Frontend | `frontend/src/`, `package*.json`, configs | Copied (`node_modules/` & `dist/` excluded; reinstalled cleanly) | Tracked (`node_modules/` & `dist/` ignored) |
| Configs, Scripts, Docs, Tests | `configs/`, `scripts/`, `docs/`, `tests/` | Copied intact | Tracked |
| Datasets (`DIV2K` + `forensic_combined`) | `datasets/raw/` (~1,974 PNGs, ~1.4 GB) | Copied locally to `MTM111\datasets\raw\` | Ignored in `.gitignore` |
| Dataset Manifests & Docs | `datasets/manifests/`, `datasets/README.md` | Copied intact | Tracked |
| Trained Checkpoints & FAISS Index | `models/**/*.pt` (~106.5 MB total), `reference.faiss` | Copied locally to `MTM111\models\` | Binary weights ignored; `registry.json`, `experiments.jsonl`, `reference_metadata.json` tracked |
| Virtual Environment | `.venv/` | Not copied (contained old path shebangs); recreated cleanly via `setup_windows.ps1` | Ignored |
| Runtime Storage | `storage/` | Excluded from copy (clean runtime directory created on startup) | Ignored |

## 3. Hardcoded Path Scan

A regex scan for `ab-xy-z`, `91860`, and `C:\Users` across all non-binary source, config, script, and test files found **zero hardcoded paths in code**. Only historical documentation notes (`docs/implementation_plan.md`, `docs/INSTALLATION.md`, `docs/USER_GUIDE.md`, `docs/MASTER_DEVELOPMENT_STATUS.md`, `docs/FINAL_PROJECT_COMPLETION_REPORT.md`, and `.env.example`) referenced `ImageTraceAI` or the previous folder path; these are updated for `MTM111`.
