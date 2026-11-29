# ImageTrace AI — Experiment Log

All experiments below were executed on **NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM)** using `torch 2.8.0+cu126` (`AMP FP16` enabled), deterministic seed `42`, and source-separated splits (`zero source leakage`). Full per-epoch histories are stored in `models/registry/experiments.jsonl`.

## Summary Comparison Table

| Experiment | Task | Model / Architecture | Dataset & Test Split | Key Held-Out Test Metrics | Checkpoint |
|---|---|---|---|---|---|
| **Restoration v1.0.0** | 2× Super-Resolution | Bicubic Baseline vs. `ResidualSRNet` (8 res-blocks, 48 ch) | `DIV2K_HR_subset_60` (42 train / 9 val / 9 test) | Bicubic: PSNR `28.5546 dB`, SSIM `0.8861`, LPIPS `0.2070` <br> **CNN**: PSNR **`28.9780 dB`** (+0.4234), SSIM **`0.8921`**, LPIPS **`0.1584`** | `models/restoration/residual_sr_2x_v1.0.0.pt` |
| **Classifier v1.0.0** | Manipulation Classification | `ResNet18` (2-epoch frozen warmup + fine-tune) | `forensic_combined_v1` (1,340 train / 287 val / 287 test) | Accuracy **`0.8362`**, Precision **`0.8239`**, Recall **`0.8417`**, F1 **`0.8327`**, ROC-AUC **`0.9107`**, CM `[[123, 25], [22, 117]]` | `models/classification/resnet18_forensic_v1.0.0.pt` |
| **Localization v1.0.0** | Tampering Localization (Baseline) | `CompactUNet` (from scratch, unweighted BCE+Dice) | `forensic_combined_masks_v1` (636 train / 139 val / 139 test) | Dice `0.0384`, IoU `0.0245`, Pixel Prec `0.0747`, Pixel Rec `0.0801` | `models/localization/compact_unet_v1.0.0.pt` |
| **Localization v1.1.0** | Tampering Localization (Active) | `ResNet18UNet` (ImageNet encoder + `pos_weight=4.0` BCE+Dice) | `forensic_combined_masks_v1` (636 train / 139 val / 139 test) | Dice **`0.2570`**, IoU **`0.1926`**, Pixel Prec **`0.2594`**, Pixel Rec **`0.4354`** | `models/localization/resnet18_unet_v1.1.0.pt` |
| **Retrieval v1.0.0** | Local Reference Retrieval | `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`) + `FAISS IndexFlatIP` | `DIV2K_60_plus_ForensicAuth_240` (300 refs, 40 forwarded queries) | Top-1 **`1.0000`**, Top-5 **`1.0000`**, MRR **`1.0000`** | `models/embeddings/reference.faiss` |

## Key Engineering Observations
- **From-Scratch U-Net vs. Pretrained Encoder (`v1.0.0` -> `v1.1.0`)**: Training `CompactUNet` from scratch on 636 mixed-domain tampered masks suffered severe foreground collapse (`Dice 0.0384`). Switching to a pretrained `ResNet18UNet` encoder with positive-class weighted `BCEDiceLoss(pos_weight=4.0)` increased test Dice by **6.7×** (`0.2570`) and Pixel Recall to `0.4354` within the 4 GB VRAM budget.
- **Residual Bicubic Skip in Super-Resolution**: Predicting the high-frequency residual on top of bicubic upsampling enabled `ResidualSRNet` to surpass the bicubic baseline by Epoch 2 and achieve `+0.4234 dB` PSNR and `-0.0486` LPIPS improvement on unseen 2K test crops.
