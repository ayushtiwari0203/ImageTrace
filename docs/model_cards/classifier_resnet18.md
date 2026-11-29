# Model Card — Manipulation Classifier (`classifier_resnet18`)

- **Model ID**: `classifier_resnet18`
- **Version**: `1.0.0`
- **Architecture**: Fine-tuned `ResNet18` (`Dropout(0.3) -> Linear(512, 2)`), ImageNet pretrained weights, 2-epoch frozen-backbone warm-up followed by full fine-tuning.
- **Intended Use**: Binary image-level classification (`authentic` vs `manipulated`, with conservative `inconclusive` band for `0.35 <= p <= 0.65`).
- **Training Data**: `forensic_combined_v1` (`1,914` images from `IMD2020`, `CASIA v2.0`, and `Tampered-Images-Combined` subsets; `1,340` train / `287` val / `287` test split strictly by SHA-256 `source_id`).
- **Training Configuration**: 10 epochs, batch size 16, class-weighted `WeightedRandomSampler` + `CrossEntropyLoss`, `AdamW(lr=2e-4)`, FP16 AMP on RTX 3050 (`duration_sec=426.8s`).
- **Held-Out Test Evaluation (`287` images)**:
  - **Accuracy**: `0.8362`
  - **Precision**: `0.8239`
  - **Recall**: `0.8417`
  - **F1-Score**: `0.8327`
  - **ROC-AUC**: `0.9107`
  - **Confusion Matrix** (`[authentic, manipulated]`): `[[123, 25], [22, 117]]`
- **Checkpoint**: `models/classification/resnet18_forensic_v1.0.0.pt` (SHA-256 `5fa5ca75b3ad677a85f7a6f4bf3f1013740f2021caadc2cbc31a9cfb370c7bb2`)
- **Limitations**: Predictions are statistical estimates, not legal proof. Performance may drop on unseen camera sensors, heavy social-media recompression, or novel generative edits.
