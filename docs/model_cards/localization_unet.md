# Model Card — Tampering Localization U-Net (`localization_unet`)

- **Model ID**: `localization_unet`
- **Active Version**: `1.1.0` (upgraded from `1.0.0` `CompactUNet` baseline)
- **Architecture**: `ResNet18UNet` — ImageNet-pretrained `ResNet18` encoder (`conv1`..`layer4`) paired with skip-connected transposed-convolution U-Net decoder outputting a 1-channel pixel-level manipulation probability map.
- **Intended Use**: Highlight model-suspected manipulated regions on uploaded images for human technical review.
- **Training Data**: `forensic_combined_masks_v1` — `914` manipulated images with verified aligned binary pixel masks (`636` train / `139` val / `139` test, split strictly by SHA-256 `source_id`).
- **Training Configuration (`v1.1.0`)**: 15 epochs, `256×256` input resolution, batch size 8, `BCEDiceLoss(bce_weight=0.35, dice_weight=0.65, pos_weight=4.0)`, `AdamW(lr=3e-4)`, FP16 AMP on RTX 3050 (`duration_sec=10325.11s`).
- **Held-Out Test Evaluation (`139` masked test images)**:
  - **Baseline `CompactUNet` (`v1.0.0`, from scratch)**: Dice `0.0384` | IoU `0.0245` | Pixel Precision `0.0747` | Pixel Recall `0.0801`
  - **Active `ResNet18UNet` (`v1.1.0`, pretrained encoder)**: Dice **`0.2570`** | IoU **`0.1926`** | Pixel Precision **`0.2594`** | Pixel Recall **`0.4354`**
- **Checkpoint**: `models/localization/resnet18_unet_v1.1.0.pt` (SHA-256 `74ead5675dc96acf551e4685dc8fbc94f0fc480966898cf57bb54686f8aa7c5c`)
- **Limitations**: Highlighted heatmap regions represent model-suspected pixel probability only and are **not** legal proof of manipulation. Localization recall and precision vary substantially across manipulation types (copy-move vs. splicing vs. generative inpainting) and compression history.
