# ImageTrace AI — Final Project Completion Report

**Date:** 2026-11-29  
**Target Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM) + CPU fallback  
**Software Stack:** Python 3.9.1, PyTorch `2.8.0+cu126`, Torchvision `0.23.0+cu126`, OpenCV `4.11.0`, Pillow `11.1.0`, OpenCLIP `2.32.0`, FAISS `1.10.0`, FastAPI `0.128.8`, React `18.3.1` + TypeScript `5.6.3` + Vite `6.4.6`.

---

## 1. Executive Summary

ImageTrace AI has been built, trained, evaluated, integrated, and verified end-to-end across all development phases (Phases 1–11). Every capability exposed in the React + TypeScript web interface is backed by real PyTorch/FAISS/Pillow implementations, SHA-256-verified checkpoints registered in `models/registry/registry.json`, and real evaluation metrics computed on held-out, source-separated test splits.

---

## 2. Real Datasets Prepared & Audited

All datasets were downloaded, validated for file signatures and corruption, checked for exact/near duplicates, and split strictly by `source_id` (`SHA-256` content identity) to guarantee **zero source leakage**:

1. **Restoration & Reference Set (`DIV2K_HR_subset_60`)**:
   - Source: `HF:mAiello00/DIV2K` (`DIV2K_train_HR/0001.png`–`0060.png`, academic/research license).
   - Audit: 60 valid PNGs, 0 rejected, 0 duplicates.
   - Splits: `42 train` / `9 val` / `9 test`.
2. **Forensic Classification & Localization Set (`forensic_combined_v1`)**:
   - Sources: `KhangTruong/Tampered-Images-Combined-Dataset-Real` (1,000 authentic), `KhangTruong/Tampered-Images-Combined-Dataset-Fake` + `KhangTruong/Casia-v2.0-Fake` (914 manipulated images with aligned binary masks), all `CC-BY-SA-4.0`.
   - Audit: `1,914` valid images (`1,000` authentic, `914` manipulated with non-zero aligned masks), 0 rejected, 0 exact duplicates.
   - Classification splits: `1,340 train` / `287 val` / `287 test`.
   - Localization mask splits: `636 train` / `139 val` / `139 test`.

---

## 3. Trained Models & Held-Out Test Metrics

| Model ID | Architecture & Version | Training Config (RTX 3050 4GB, AMP) | Held-Out Test Evaluation | Checkpoint (`SHA-256`) |
|---|---|---|---|---|
| `restoration_srcnn_2x` | `ResidualSRNet` `v1.0.0` (8 res-blocks, 48 ch, PixelShuffle 2× + bicubic residual) | 20 epochs, 128×128 HR patches, batch 8, L1 loss (`327.5s`) | **CNN PSNR `28.9780 dB`** vs. Bicubic `28.5546 dB` (**+0.4234 dB**); **CNN SSIM `0.8921`** vs. `0.8861`; **CNN LPIPS `0.1584`** vs. `0.2070` (`9` unseen 2K images) | `models/restoration/residual_sr_2x_v1.0.0.pt` (`83f8bc66...`) |
| `classifier_resnet18` | `ResNet18` `v1.0.0` (2-epoch frozen warmup + fine-tuning) | 10 epochs, 224×224, batch 16, class-weighted sampler & CE loss (`426.8s`) | **Accuracy `0.8362`**, **Precision `0.8239`**, **Recall `0.8417`**, **F1 `0.8327`**, **ROC-AUC `0.9107`**, Confusion Matrix `[[123, 25], [22, 117]]` (`287` unseen images) | `models/classification/resnet18_forensic_v1.0.0.pt` (`5fa5ca75...`) |
| `localization_unet` | `CompactUNet` `v1.0.0` (baseline) -> **`ResNet18UNet` `v1.1.0`** (active) | 15 epochs, 256×256, batch 8, `BCEDiceLoss(pos_weight=4.0)` (`10325.1s`) | Baseline `v1.0.0`: Dice `0.0384`, IoU `0.0245` <br> **Active `v1.1.0`**: **Dice `0.2570`**, **IoU `0.1926`**, **Pixel Precision `0.2594`**, **Pixel Recall `0.4354`** (`139` unseen masks) | `models/localization/resnet18_unet_v1.1.0.pt` (`74ead567...`) |
| `retrieval_openclip_faiss` | `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`) + `FAISS IndexFlatIP` `v1.0.0` | Local index over `300` clean reference images (`60` DIV2K + `240` authentic) | **Top-1 `1.0000`**, **Top-5 `1.0000`**, **MRR `1.0000`** (`40` forwarded/degraded queries) | `models/embeddings/reference.faiss` (`c398372b...`) |

---

## 4. Application Architecture & Security Controls

- **Backend (`backend/app/`)**: FastAPI `/api/v1` routes covering upload validation, non-blocking background job queue (`LocalJobManager`), independent 5-module orchestration (`UnifiedAnalysisEngine`), SHA-256-checked `ModelRegistry`, experiment history (`ExperimentStore`), hardware VRAM telemetry, derived artifact serving, JSON/ReportLab PDF report generation, and user-controlled cascading deletion (`DELETE /api/v1/images/{image_id}`).
- **Frontend (`frontend/src/`)**: Responsive React + TypeScript application supporting `Overview`, `New Investigation`, `Investigation Results`, `Restoration Lab` (with interactive Bicubic vs. CNN comparison slider), `Forensic Lab` (probabilities + zoomable heatmap/overlay), `Source Matches`, `Metadata Explorer`, `Model Center`, `Experiment Center`, and `Reports` (with native `<dialog>` delete confirmation and system-aware `light dark` color scheme).
- **Privacy & Integrity**: Magic-byte verification, 20 MiB / 25 MP upload guards, immutable originals separated from derived outputs, GPS redaction by default in exported reports, and explicit scientific disclaimers on every AI output.

---

## 5. Automated Verification Results

1. **Backend, ML, Data Pipeline & API (`pytest tests -v`)**:
   - **27 passed in 21.84s** across `test_validation.py`, `test_degradations.py`, `test_manifest_splits.py`, `test_prepare_manifest.py`, `test_audit_and_simulator.py`, `test_registry_and_restoration.py`, `test_classifier.py`, `test_localization.py`, `test_retrieval.py`, `test_metadata.py`, and `test_api_and_pipeline.py`.
2. **Live 5-Module End-to-End Test (`scripts/verify_e2e.py`)**:
   - **PASSED** (`11,545.03 ms` total duration) against unseen test sample `for_cf1095213301f65c__fake_s1_471.png` using all 4 real checkpoints on CUDA:
     - `classification`: `manipulated` (`p_manipulated=0.899034`, `p_authentic=0.100966`, `cuda`)
     - `localization`: `suspected_area_ratio=0.247986`, `max_probability=0.996621`, downloadable heatmap & overlay PNGs
     - `retrieval`: returned real top-1 candidate from `HF:TamperedCombinedReal/IMD2020` (`similarity=0.410816`)
     - `restoration`: 2× upscaled `256×256 -> 512×512` (`cnn_available=true`, `cuda`)
     - `metadata` + JSON/PDF export (`%PDF`) + full deletion verified.
3. **Frontend Build & Tests (`frontend/`)**:
   - `npm run build` (`tsc -b && vite build`): succeeded in `702 ms`.
   - `npm test` (`vitest run`): **1 passed (1)** in `5.17 s`.

---

## 6. Known Limitations & Future Improvements

- Tampering localization (`Dice 0.2570`) is an active preliminary model trained on 636 mixed-domain masks; multi-domain high-resolution noise-stream fusion (e.g., SRM/Bayar filters + larger mask datasets) would improve localization sharpness.
- External `exiftool` CLI is not installed on the host `PATH`; container inspection uses `piexif` + Pillow and accurately reports stripped EXIF tags as `unavailable`.
- Uploaded image retention cleanup (`IMAGETRACE_RETENTION_HOURS=24`) relies on user deletion (`DELETE /api/v1/images/{image_id}`) or manual/scheduled cleanup of `storage/`.

---

## 7. Deployment / Launch Instructions

Run `.\scripts\run_all.ps1` (or `.\scripts\start_app.ps1`) from the repository root (`MTM111\`) to start both FastAPI (`http://127.0.0.1:8000`) and Vite (`http://localhost:5173`), then upload any JPEG, PNG, or WebP image in the **New Investigation** tab.
