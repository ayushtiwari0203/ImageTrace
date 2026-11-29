# ImageTrace AI — User Guide

## Starting the Application
Run `.\scripts\run_all.ps1` from the repository root (`MTM111/`) and open `http://localhost:5173` in your browser (API docs are at `http://127.0.0.1:8000/docs`).

## Investigation Workflow

1. **Overview**: View GPU/CPU hardware telemetry, verified checkpoint statuses, dataset manifest counts, and past investigations.
2. **New Investigation**:
   - Drag-and-drop or browse for a `JPEG`, `PNG`, or `WebP` image (up to 20 MiB / 25 MP).
   - Select any combination of the five modules (`Metadata`, `Manipulation Classification`, `Tampering Localization`, `Source Retrieval`, `2x Super-Resolution`).
   - Confirm local consent and click **Run Investigation**. Progress updates live per module.
3. **Restoration Lab**: Use the interactive slider to compare the deterministic Bicubic 2× baseline against the `ResidualSRNet` 2× AI estimate.
4. **Forensic Lab**: Inspect `authentic` / `manipulated` / `inconclusive` class probabilities and toggle or zoom the `CompactUNet` suspected-tampering heatmap overlay.
5. **Source Matches**: Browse top-k visually similar candidates from the local OpenCLIP + FAISS index along with cosine similarity and dHash distances.
6. **Metadata Explorer**: View extracted EXIF camera/time/GPS tags alongside explicit `Unavailable (not in file)` indicators for stripped metadata.
7. **Model & Experiment Centers**: Inspect SHA-256-verified checkpoint paths, held-out test metrics, and training loss/validation curves.
8. **Reports & Deletion**: Download consolidated JSON or PDF investigation reports (GPS omitted by default unless opted in) or permanently delete uploaded images and derived outputs via **Delete Image & Artifacts**.
