# Model Card — OpenCLIP + FAISS Local Reference Retrieval (`retrieval_openclip_faiss`)

- **Model ID**: `retrieval_openclip_faiss`
- **Version**: `1.0.0`
- **Architecture**: `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k` pretrained image encoder, 512-dim L2-normalized embeddings) + `FAISS IndexFlatIP` (exact cosine similarity search) + 64-bit perceptual `dHash` distance.
- **Intended Use**: Retrieve visually similar candidate images from a local, permission-cleared reference collection.
- **Indexed Reference Collection (`300` images)**: `60` DIV2K HR images + `240` authentic images from `forensic_combined` (`DIV2K_60_plus_ForensicAuth_240`).
- **Evaluation (`40` forwarded/degraded query images generated with `ForwardedImageSimulator`: `messaging_standard`, `social_recompress`, `screenshot_crop_blur`)**:
  - **Top-1 Accuracy**: `1.0000`
  - **Top-5 Accuracy**: `1.0000`
  - **Mean Reciprocal Rank (MRR)**: `1.0000`
- **Index Artifact**: `models/embeddings/reference.faiss` (SHA-256 `c398372bf7758e2497abb31f3767517ead7a5257ac1e91d2d9596e44502bcd64`) + `models/embeddings/reference_metadata.json`.
- **Limitations**: Searches only the local indexed reference set (not internet-wide search). Visual similarity does not prove original authorship or copyright ownership.
