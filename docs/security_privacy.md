# Security & Data Privacy Architecture

## Upload & Storage Controls
- **Extension, MIME & Magic-Byte Validation**: Both `.jpg` and `.jpeg` (case-insensitive: `.jpg`, `.jpeg`, `.JPG`, `.JPEG`, `.Jpg`, `.Jpeg`) as well as `.png` and `.webp` are accepted, normalized internally to standard MIME types (`image/jpeg`, `image/png`, `image/webp`), and strictly verified by binary header signatures and full Pillow decoding rather than trusting filename extensions or MIME headers alone.
- **Resource & Bomb Guards**: Enforces `max_file_bytes` (20 MiB default) and `max_image_pixels` (25 MP default) before full bitstream decoding.
- **UUID Isolation**: Uploaded files and analyses are addressed exclusively by server-generated UUIDs. Arbitrary filesystem paths are rejected.
- **Immutable Originals**: Original uploads under `storage/uploads/` are never overwritten; previews and AI outputs are written separately under `storage/previews/` and `storage/derived/`.
- **User-Controlled Deletion**: `DELETE /api/v1/images/{image_id}` permanently deletes the original upload, preview, derived artifacts, analysis JSON, and generated PDF reports.

## Privacy Defaults
- **GPS Redaction by Default**: Exported JSON/PDF reports (`/api/v1/report/{analysis_id}`) omit GPS coordinates (`include_gps=false`) unless explicitly enabled by the user.
- **No External Uploads**: All inference, FAISS indexing, and metadata extraction run locally; user uploads are never sent to external APIs.
- **No Face Recognition / Identity Attribution**: Strictly outside project scope.
- **No Secrets in Code or Frontend**: `.env` is git-ignored and frontend calls only relative `/api/v1` endpoints.
