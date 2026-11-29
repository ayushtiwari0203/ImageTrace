"""Tests for CompactUNet tampering localization network, loss, metrics, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from imagetrace.evaluation.metrics_localization import BCEDiceLoss, compute_localization_metrics
from imagetrace.models.localization.inference import LocalizationPredictor
from imagetrace.models.localization.network import CompactUNet, ResNet18UNet


def test_unet_shapes_loss_and_metrics() -> None:
    net = CompactUNet(in_channels=3, out_channels=1, base_channels=16)
    x = torch.rand(2, 3, 128, 128)
    logits = net(x)
    assert logits.shape == (2, 1, 128, 128)

    target = (torch.rand(2, 1, 128, 128) > 0.7).float()
    loss = BCEDiceLoss()(logits, target)
    assert torch.isfinite(loss)

    gt = np.zeros((32, 32), dtype=np.float32)
    gt[8:16, 8:16] = 1.0
    perfect = gt.copy()
    m = compute_localization_metrics(perfect, gt)
    assert m == {"iou": 1.0, "dice": 1.0, "pixel_precision": 1.0, "pixel_recall": 1.0}


def test_localization_checkpoint_and_missing_model_handling(tmp_path: Path) -> None:
    net = CompactUNet(in_channels=3, out_channels=1, base_channels=16)
    ckpt = tmp_path / "unet.pt"
    torch.save(
        {
            "version": "test-unet-1",
            "arch_config": {"in_channels": 3, "out_channels": 1, "base_channels": 16, "input_size": 128},
            "state_dict": net.state_dict(),
        },
        ckpt,
    )

    img = np.random.default_rng(3).integers(0, 256, size=(96, 120, 3), dtype=np.uint8)
    pred = LocalizationPredictor(ckpt, prefer_gpu=False).predict(img)
    assert pred.status == "completed"
    assert pred.prob_map is not None and pred.prob_map.shape == (96, 120)
    assert pred.overlay_rgb is not None and pred.overlay_rgb.shape == (96, 120, 3)

    untrained = LocalizationPredictor(None, prefer_gpu=False).predict(img)
    assert untrained.status == "model_unavailable"
    assert untrained.prob_map is None

    rnet = ResNet18UNet(out_channels=1, pretrained=False)
    r_ckpt = tmp_path / "rnet_unet.pt"
    torch.save(
        {
            "version": "test-rnet-1",
            "arch_config": {"architecture": "resnet18_unet", "out_channels": 1, "input_size": 128},
            "state_dict": rnet.state_dict(),
        },
        r_ckpt,
    )
    r_pred = LocalizationPredictor(r_ckpt, prefer_gpu=False).predict(img)
    assert r_pred.status == "completed"
    assert r_pred.prob_map is not None and r_pred.prob_map.shape == (96, 120)
