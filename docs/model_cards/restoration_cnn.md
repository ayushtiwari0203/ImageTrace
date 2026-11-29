# Model Card — 2× Residual Super-Resolution CNN (`restoration_srcnn_2x`)

- **Model ID**: `restoration_srcnn_2x`
- **Version**: `1.0.0`
- **Architecture**: `ResidualSRNet` (8 residual blocks, 48 base channels, PixelShuffle 2× upsampler + bicubic residual skip)
- **Intended Use**: 2× single-image super-resolution estimation on degraded or low-resolution RGB images for visual inspection.
- **Training Data**: `DIV2K_HR_subset_60` (60 high-resolution PNG images from `mAiello00/DIV2K`, split strictly by `source_id`: 42 train / 9 val / 9 test; 24 paired `128x128` HR / `64x64` bicubic LR patches per train image per epoch).
- **Training Configuration**: 20 epochs, batch size 8, `L1Loss`, `AdamW(lr=2e-4)`, cosine annealing, FP16 AMP on NVIDIA RTX 3050 Laptop GPU (`duration_sec=327.5s`).
- **Held-Out Test Evaluation (`test` split, 9 unseen 2K images, 512×512 center crops)**:
  - **Bicubic 2× Baseline**: PSNR `28.5546 dB` | SSIM `0.8861` | LPIPS `0.2070`
  - **ResidualSRNet 2× CNN**: PSNR **`28.9780 dB`** (+0.4234 dB) | SSIM **`0.8921`** (+0.0060) | LPIPS **`0.1584`** (-0.0486)
- **Checkpoint**: `models/restoration/residual_sr_2x_v1.0.0.pt` (SHA-256 `83f8bc66a30ca6c1d3ca089f9308d5146e498cd1207dd7bd257bc44da83808cc`)
- **Limitations**: Trained on bicubic-downscaled pairs; severe JPEG ringing, motion blur, or extreme noise may produce smooth or hallucinated edges. Outputs are estimates, not guaranteed original pixels.
