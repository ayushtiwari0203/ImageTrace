# JPG and JPEG Compatibility Report — ImageTrace AI (`MTM111`)

**Date:** 2026-11-29  
**Project Root:** `%USERPROFILE%\Desktop\4vu5h\MTM111\`  

---

## 1. Root Cause Investigation

An end-to-end audit across frontend, backend API, image decoder, metadata inspection, preprocessing, and model pipelines identified the following causes of inconsistent `.jpg` vs. `.jpeg` handling:

1. **Frontend File Picker `accept` Attribute (`frontend/src/components/InvestigatePage.tsx`)**:
   - The `<input type="file">` used only `accept="image/png,image/jpeg,image/webp"`. On Windows File Explorer / Chromium setups without explicit extension mapping or with `.JPG`/`.Jpg` files, omitting explicit `.jpg,.jpeg,.JPG,.JPEG` extensions caused inconsistent file-picker filtering.
   - Drag-and-drop and file selection lacked client-side extension/MIME normalization (`image/jpg`, `image/pjpeg`, case-insensitive `.jpg`/`.jpeg`) and immediate clear error reporting for unsupported extensions.
2. **Backend Extension & MIME Normalization (`src/imagetrace/engines/pipeline.py`, `backend/app/api/v1/routes.py`, `backend/app/schemas/api.py`)**:
   - `upload_image` / `store_upload` did not read or validate `UploadFile.content_type` (`image/jpeg`, `image/jpg`, `image/pjpeg`), did not validate normalized file extensions (`Path(filename).suffix.lower()`), and did not expose normalized `mime_type: "image/jpeg"` in `UploadResponse` or `StoredImageInfo`.
   - `store_upload` unconditionally renamed `.jpeg` uploads to `.jpg` instead of preserving valid normalized `.jpg` or `.jpeg` suffixes on immutable uploads.
3. **Pillow JPEG Container Variant (`MPO` / `JFIF`) in Decoder (`src/imagetrace/data/validation.py`)**:
   - `_FORMAT_ALIASES` mapped `"JPG"` and `"JPEG"` to `"JPEG"`, but omitted `"MPO"` (Multi-Picture Object, common on modern smartphone `.jpg` camera photos starting with `\xff\xd8\xff`) and `"JFIF"`, causing valid `.jpg` camera photos to trigger a `"Container format mismatch: signature=JPEG, decoded=MPO"` error.

---

## 2. Changes Implemented

- **Decoder & Normalization (`src/imagetrace/data/validation.py`, `src/imagetrace/data/__init__.py`)**:
  - Added `"MPO": "JPEG"` and `"JFIF": "JPEG"` to `_FORMAT_ALIASES`.
  - Added `ALLOWED_UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}`, `ALLOWED_UPLOAD_MIME_TYPES = {"image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/webp"}`, `FORMAT_TO_MIME`, `normalize_upload_extension()`, and `normalize_mime_type()`.
  - Added `mime_type` (`"image/jpeg"` for both `.jpg` and `.jpeg`) to `ValidatedImage`.
- **Backend & Storage (`src/imagetrace/engines/pipeline.py`, `backend/app/schemas/api.py`, `backend/app/api/v1/routes.py`)**:
  - Updated `store_upload()` to normalize extensions with `Path(filename).suffix.lower()`, accept `image/jpeg`, `image/jpg`, `image/pjpeg`, `image/png`, `image/webp` (and `application/octet-stream` fallback), validate magic bytes + full Pillow decoding, preserve original bytes immutably without recompression, and preserve `.jpg`/`.jpeg` storage extension.
  - Added `mime_type` to `StoredImageInfo`, `UploadResponse`, and `UnifiedAnalysisResult.input_image`.
- **Frontend (`frontend/src/components/InvestigatePage.tsx`, `frontend/src/types.ts`)**:
  - Updated `<input accept=".jpg,.jpeg,.JPG,.JPEG,.png,.PNG,.webp,.WEBP,image/jpeg,image/png,image/webp" />`.
  - Added `validateClientImageFile(file)` supporting `.jpg`, `.jpeg`, `.JPG`, `.JPEG`, `.Jpg`, `.Jpeg` and rejecting unsupported extensions cleanly on both file-picker selection and drag-and-drop.
- **Model & Pipeline Compatibility**:
  - Verified all 5 analysis modules (`metadata`, `classification`, `localization`, `retrieval`, `restoration`) and JSON/PDF reporting operate directly on validated file bytes (metadata) or decoded RGB `np.ndarray` pixels (models), with zero filename dependence on `.jpeg` vs `.jpg`.
- **Documentation**:
  - Updated `README.md`, `docs/api.md`, and `docs/security_privacy.md`.

---

## 3. Automated Tests & Live Verification Executed

| Check | Scope | Result |
|---|---|---|
| `.\.venv\Scripts\python.exe -m pytest tests -v` | 36 tests across 11 files, including 9 new tests in `tests/test_jpg_jpeg_compatibility.py` (`.jpg`, `.jpeg`, `.JPG`, `.JPEG`, `.Jpg`, `.Jpeg`, `MPO` alias, spoofed `.jpg`, corrupt JPEG, empty `.jpg`, unsupported `.gif`, oversized, excessive pixel dims, preprocessing, and full 5-module inference) | **36 passed in 24.06s** |
| Live `.jpg` vs `.jpeg` E2E API Demo (real CUDA checkpoints on `MTM111`) | Uploaded `demo_sample.jpg` and `demo_sample.jpeg` (real held-out test image encoded as JPEG), verified preview, ran all 5 modules, verified cleanup | **Both `overall_status: "completed"`, `detected_format: "JPEG"`, `mime_type: "image/jpeg"`, `classification: "manipulated"`, `localization_max_prob: 0.99221`, `retrieval_top1_score: 0.42598`, `restoration_cnn: true`** |
| Frontend Build & Vitest (`frontend/`) | `npm run build` + `npm test` (`App.test.tsx` verifying `accept` attributes, `validateClientImageFile`, and drag-and-drop `.jpg` upload vs `.txt` rejection) | **Verified below after final selector fix** |

---

## 4. Remaining Limitations

- Browser/OS drag-and-drop events occasionally provide an empty `file.type` (`""`); both frontend and backend intentionally handle this by validating the normalized extension and verifying actual magic-byte headers and full Pillow decoding on the server.
- Corrupt or non-JPEG payloads renamed to `.jpg`/`.jpeg` are always rejected at upload time (`400 Bad Request`).
