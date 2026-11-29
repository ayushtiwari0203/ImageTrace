# Datasets & Provenance Governance

This directory holds **dataset documentation and generated split manifests only**.
Raw datasets, restricted forensic benchmarks, and derived training images **must never be committed to Git**.

## Storage Layout (Local, Git-Ignored)

- `datasets/raw/<dataset_name>/` — Original immutable downloaded datasets.
- `datasets/derived/<dataset_name>/` — Reproducibly generated degraded variants.
- `datasets/manifests/` — Reproducible CSV/JSONL manifests with `source_id`, `variant_id`, `relative_path`, `transformation`, `parameters`, `mask_path`, `split`, `source_name`, and `license_notes`.

## Candidate Datasets & Access Rules

1. **DIV2K (Restoration — Phase 2)**
   - **Source**: ETH Zurich / NTIRE Challenge (<https://data.vision.ee.ethz.ch/cvl/DIV2K/>).
   - **License / Terms**: Academic / non-commercial research use; cite Agustsson & Timofte (CVPRW 2017).
   - **Usage**: Paired high-resolution source images for deterministic degradation generation (2× super-resolution / JPEG reduction). Do not redistribute bulk archives inside this repository.

2. **CASIA v1 / v2 (Manipulation Classification & Localization — Phases 3–4)**
   - **Source**: Chinese Academy of Sciences Institute of Automation (or official mirror/Kaggle distribution after verifying provenance).
   - **License / Terms**: Research-only; confirm download authorization and redistribution restrictions before use.
   - **Usage**: Use only entries with verified authentic/tampered labels and aligned ground-truth masks for localization.

3. **COVERAGE (Copy-Move Forgery Localization — Phases 3–4)**
   - **Source**: Wen et al., ICIP 2016 (<https://github.com/wenbihan/coverage>).
   - **License / Terms**: Academic research; follow upstream citation and license terms.
   - **Usage**: Small, challenging copy-move benchmark with pixel-level masks.

4. **Columbia Uncompressed Image Splicing Detection (Phases 3–4)**
   - **Source**: Columbia DVMM Lab (<https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/>).
   - **License / Terms**: Research/educational use; adhere to redistribution limits.

## Non-Negotiable Data Integrity Rules

- Always split by **`source_id`** (original image SHA-256 identity), never by filename or derived variant.
- Never tune hyperparameters or select checkpoints on the `test` split.
- Verify image-mask spatial alignment before training localization models (Phase 4).
- Document exact download dates, SHA-256 checksums, and license restrictions in `docs/dataset_card.md` whenever a new dataset is onboarded.
