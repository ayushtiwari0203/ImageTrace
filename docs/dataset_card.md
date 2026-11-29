# Dataset Card — ImageTrace AI

## 1. Overview

ImageTrace AI uses a strict provenance-tracked data pipeline (`src/imagetrace/data/`) to keep raw source images immutable, generate derived variants separately, and enforce zero source-identity leakage across `train`, `val`, and `test` splits.

## 2. Planned Benchmark Sources & Licenses

| Dataset | Role | License / Access Conditions | Redistribution Policy | Status |
|---|---|---|---|---|
| **DIV2K** | High-resolution source images for restoration pairs | Academic / research; cite Agustsson & Timofte (CVPRW 2017) | Not committed; local download only | Planned (Phase 2) |
| **CASIA v2** | Authentic vs. manipulated classification & localization | Research-only; confirm download authorization | Not committed; local download only | Planned (Phase 3–4) |
| **COVERAGE** | Copy-move tampering & pixel masks | Academic research; cite Wen et al. (ICIP 2016) | Not committed; local download only | Planned (Phase 3–4) |
| **Columbia Splicing** | Splicing detection & masks | Research/educational; Columbia DVMM terms | Not committed; local download only | Planned (Phase 3–4) |

> **Current Phase 1 Status**: No external dataset archives are bundled. Phase 1 tests run against deterministic synthetic images generated at test time in temporary directories.

## 3. Split Logic & Leakage Prevention

- Every validated original image is hashed by content (`SHA-256`) to derive a canonical `source_id = "src_<sha256[:16]>"`.
- All derived variants (`jpeg_compression`, `resize`, `crop`, `gaussian_blur`, `gaussian_noise`, `repeated_reencoding`, `combined`) inherit the exact `source_id` of their parent image.
- `assign_source_group_splits()` partitions unique `source_id`s deterministically (default `70% / 15% / 15%` with `seed: 42`) so variants of the same original image never cross between `train`, `val`, and `test`.
- `verify_no_source_leakage()` raises a `ValueError` if any `source_id` appears in multiple splits.

## 4. Transformation Generation

Degradations are configured in `configs/data.yaml` and executed with explicit per-variant seeds via `src/imagetrace/data/degradations.py`:
- **JPEG Compression**: quality levels `[30, 50, 70, 90]`
- **Resize Roundtrip**: scales `[0.5, 0.75]` with bicubic/bilinear/area/lanczos interpolation
- **Crop**: seeded or center crops at fractions `[0.75, 0.85]`
- **Gaussian Blur**: sigmas `[0.8, 1.5, 2.5]`
- **Gaussian Noise**: zero-mean additive Gaussian noise with sigmas `[5.0, 15.0, 25.0]` on `[0, 255]` scale
- **Repeated Re-encoding**: multi-pass JPEG quality schedules (`[75, 50]`, `[85, 65, 45]`)
- **Combined**: ordered multi-step pipelines recording exact step parameters

## 5. Known Biases & Limitations

- Synthetic degradations model controlled compression, blur, noise, and resampling; they do not capture every real-world social-media platform re-encoding pipeline or camera ISP artifact.
- Compression-level distributions in public splicing datasets (e.g., authentic JPEG vs. uncompressed PNG masks) can introduce format shortcuts; Phase 3 evaluation must test cross-format and cross-dataset generalization explicitly.
- Removed EXIF/GPS/timestamp metadata cannot be inferred from pixel values and must always be reported as unavailable.
