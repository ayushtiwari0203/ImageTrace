# ImageTrace AI — Known Limitations & Scientific Boundaries

1. **Restoration Is an Estimate, Not True Pixel Recovery**:
   - The 2× super-resolution CNN (`ResidualSRNet`) synthesizes plausible high-frequency texture conditioned on downscaled training pairs. Generated details must never be interpreted as exact ground-truth recovery of lost information.
2. **Irrecoverable / Stripped Metadata**:
   - Re-encoding, messaging apps, and format conversions commonly strip EXIF, camera model, timestamp, and GPS tags. When absent, ImageTrace AI explicitly marks fields as `unavailable` and never guesses metadata from image appearance.
3. **Statistical Predictions Are Not Legal Proof**:
   - Manipulation classification (`ResNet18`) and tampering localization (`CompactUNet`) produce probabilistic estimates influenced by compression, resizing, and training distribution shifts. Low-confidence classifications in `[0.35, 0.65]` are reported conservatively as `inconclusive`.
4. **Local-Only Source Retrieval**:
   - OpenCLIP + FAISS retrieval searches only the locally indexed, permission-cleared reference collection. It is not internet-wide reverse image search, and high cosine similarity does not prove source ownership or provenance.
5. **Dataset Domain & Compression Bias**:
   - Forensic benchmarks (IMD2020, CASIA v2.0, combined subsets) can contain format/compression distribution differences between authentic and tampered subsets. Cross-dataset generalization degrades under heavy social-media recompression.
6. **Hardware Envelope (4 GB VRAM)**:
   - Training and inference are tuned for an NVIDIA RTX 3050 Laptop GPU (4 GB VRAM) using compact architectures, AMP mixed precision, patch/tiled processing, and automatic CPU fallback.
7. **Out-of-Scope Capabilities**:
   - Face recognition, personal identity attribution, cloud reverse image search, and social-media scraping are explicitly excluded.
