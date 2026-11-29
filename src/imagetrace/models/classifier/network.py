"""Image-level manipulation classification models (ResNet18 baseline + EfficientNet-B0 comparison)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ManipulationClassifierNet(nn.Module):
    """Binary manipulation classifier supporting ResNet18 and EfficientNet-B0 backbones."""

    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.num_classes = num_classes

        if self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            in_feats = net.fc.in_features
            net.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_feats, num_classes),
            )
            self.backbone = net
        elif self.backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            in_feats = net.classifier[1].in_features
            net.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_feats, num_classes),
            )
            self.backbone = net
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose 'resnet18' or 'efficientnet_b0'.")

    def set_backbone_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze feature extractor parameters while keeping classifier head trainable."""
        head_prefix = "fc" if self.backbone_name == "resnet18" else "classifier"
        for name, param in self.backbone.named_parameters():
            if name.startswith(head_prefix):
                param.requires_grad = True
            else:
                param.requires_grad = not frozen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
