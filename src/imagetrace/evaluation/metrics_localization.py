"""Segmentation losses and pixel-level localization metrics (IoU, Dice, precision, recall)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy (with logits) and Soft Dice loss."""

    def __init__(
        self,
        bce_weight: float = 0.35,
        dice_weight: float = 0.65,
        pos_weight: float = 4.0,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.register_buffer("pos_weight_tensor", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight_tensor.to(logits.device)
        )
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice.mean()
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def compute_localization_metrics(
    prob_map: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute IoU, Dice, pixel precision, and pixel recall for binary masks."""
    pred = (prob_map >= threshold).astype(np.uint8).ravel()
    targ = (gt_mask > 0.5).astype(np.uint8).ravel()

    tp = float(np.sum((pred == 1) & (targ == 1)))
    fp = float(np.sum((pred == 1) & (targ == 0)))
    fn = float(np.sum((pred == 0) & (targ == 1)))

    if tp + fp + fn == 0:
        return {"iou": 1.0, "dice": 1.0, "pixel_precision": 1.0, "pixel_recall": 1.0}

    iou = tp / max(tp + fp + fn, 1e-8)
    dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)
    precision = tp / max(tp + fp, 1e-8)
    recall = tp / max(tp + fn, 1e-8)
    return {
        "iou": round(float(iou), 4),
        "dice": round(float(dice), 4),
        "pixel_precision": round(float(precision), 4),
        "pixel_recall": round(float(recall), 4),
    }
