"""Tests for ModelRegistry and 2x Restoration CNN architecture, checkpointing, and tiled inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from imagetrace.evaluation.metrics_restoration import compute_psnr, compute_ssim
from imagetrace.models.registry import ModelRegistry, ModelRegistryEntry
from imagetrace.models.restoration.inference import RestorationPredictor, bicubic_upscale_2x
from imagetrace.models.restoration.network import ResidualSRNet


def test_model_registry_lifecycle_and_corruption_detection(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    entries = registry.list_verified()
    assert len(entries) >= 4
    assert all(e.status == "not_trained" for e in entries)

    ckpt_rel = Path("models") / "restoration" / "dummy.pt"
    ckpt = tmp_path / ckpt_rel
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"real-checkpoint-bytes-v1")

    registered = registry.register(
        ModelRegistryEntry(
            model_id="restoration_srcnn_2x",
            model_name="2x SR",
            task="restoration",
            architecture="ResidualSRNet",
            version="1.0.0",
            checkpoint_path=ckpt_rel.as_posix(),
        )
    )
    assert registered.status == "ready"
    assert registry.verify_entry("restoration_srcnn_2x").status == "ready"

    # Simulate tampered/corrupted checkpoint
    ckpt.write_bytes(b"corrupted-bytes")
    assert registry.verify_entry("restoration_srcnn_2x").status == "corrupted"


def test_residual_srnet_shapes_checkpoint_and_tiled_cpu_inference(tmp_path: Path) -> None:
    model = ResidualSRNet(in_channels=3, base_channels=16, num_residual_blocks=2, scale_factor=2)
    x = torch.rand(2, 3, 32, 40)
    y = model(x)
    assert y.shape == (2, 3, 64, 80)
    assert torch.all(torch.isfinite(y))

    ckpt_path = tmp_path / "sr_test.pt"
    torch.save(
        {
            "version": "test-0.1",
            "arch_config": {"in_channels": 3, "base_channels": 16, "num_residual_blocks": 2, "scale_factor": 2},
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    predictor = RestorationPredictor(ckpt_path, prefer_gpu=False, tile_size=48, tile_overlap=8)
    lr_rgb = np.random.default_rng(7).integers(0, 256, size=(64, 72, 3), dtype=np.uint8)
    pred = predictor.predict(lr_rgb)

    assert pred.bicubic_rgb.shape == (128, 144, 3)
    assert pred.cnn_rgb is not None
    assert pred.cnn_rgb.shape == (128, 144, 3)
    assert pred.device_used == "cpu"
    assert pred.model_version == "test-0.1"

    bic_self_psnr = compute_psnr(pred.bicubic_rgb, pred.bicubic_rgb)
    assert bic_self_psnr > 90.0
    assert compute_ssim(pred.bicubic_rgb, pred.bicubic_rgb) == 1.0

    # Without checkpoint, returns bicubic only and warns
    no_ckpt_pred = RestorationPredictor(None, prefer_gpu=False).predict(lr_rgb)
    assert no_ckpt_pred.cnn_rgb is None
    assert np.array_equal(no_ckpt_pred.bicubic_rgb, bicubic_upscale_2x(lr_rgb))
