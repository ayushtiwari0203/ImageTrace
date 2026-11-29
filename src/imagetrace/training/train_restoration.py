"""Training and evaluation pipeline for 2x ResidualSRNet vs Bicubic baseline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from imagetrace.config import set_global_seed
from imagetrace.data.manifest import ManifestRecord, read_manifest_jsonl
from imagetrace.data.splits import verify_no_source_leakage
from imagetrace.evaluation.metrics_restoration import LPIPSMeter, compute_psnr, compute_ssim
from imagetrace.models.registry import ModelRegistry, ModelRegistryEntry
from imagetrace.models.restoration.inference import RestorationPredictor, bicubic_upscale_2x
from imagetrace.models.restoration.network import ResidualSRNet
from imagetrace.training.experiments import ExperimentRecord, ExperimentStore


class SRPatchDataset(Dataset):
    """Paired 2x super-resolution patch dataset constructed from HR manifest records."""

    def __init__(
        self,
        project_root: Path,
        records: list[ManifestRecord],
        hr_patch_size: int = 128,
        patches_per_image: int = 16,
        seed: int = 42,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.hr_patch_size = int(hr_patch_size)
        self.patches_per_image = int(patches_per_image)
        self.seed = int(seed)
        self.images: list[np.ndarray] = []

        for rec in records:
            img_path = self.project_root / rec.relative_path
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            if rgb.shape[0] >= self.hr_patch_size and rgb.shape[1] >= self.hr_patch_size:
                self.images.append(rgb)

        if not self.images:
            raise ValueError("No valid HR images large enough for hr_patch_size.")

    def __len__(self) -> int:
        return len(self.images) * self.patches_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[index % len(self.images)]
        h, w = img.shape[:2]
        rng = np.random.default_rng(self.seed + index)
        y0 = int(rng.integers(0, h - self.hr_patch_size + 1))
        x0 = int(rng.integers(0, w - self.hr_patch_size + 1))
        hr = img[y0 : y0 + self.hr_patch_size, x0 : x0 + self.hr_patch_size]

        # Random flip/rotation augmentation applied consistently to HR before LR downscale
        if rng.random() < 0.5:
            hr = np.fliplr(hr).copy()
        if rng.random() < 0.5:
            hr = np.flipud(hr).copy()

        lr_size = self.hr_patch_size // 2
        lr = cv2.resize(hr, (lr_size, lr_size), interpolation=cv2.INTER_CUBIC)

        lr_t = torch.from_numpy(lr.copy()).permute(2, 0, 1).float().div(255.0)
        hr_t = torch.from_numpy(hr.copy()).permute(2, 0, 1).float().div(255.0)
        return lr_t, hr_t


def _center_hr_crop(rgb: np.ndarray, crop_size: int = 512) -> np.ndarray:
    h, w = rgb.shape[:2]
    ch = min(h - (h % 2), crop_size)
    cw = min(w - (w % 2), crop_size)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return rgb[y0 : y0 + ch, x0 : x0 + cw]


def evaluate_restoration_split(
    project_root: Path,
    records: list[ManifestRecord],
    predictor: RestorationPredictor,
    eval_crop_size: int = 512,
    compute_lpips_flag: bool = True,
) -> dict[str, Any]:
    """Evaluate Bicubic baseline and ResidualSRNet on a held-out split."""
    lpips_meter = LPIPSMeter(device=str(predictor.device)) if compute_lpips_flag else None

    bic_psnrs: list[float] = []
    bic_ssims: list[float] = []
    cnn_psnrs: list[float] = []
    cnn_ssims: list[float] = []
    bic_lpips: list[float] = []
    cnn_lpips: list[float] = []

    for rec in records:
        with Image.open(project_root / rec.relative_path) as im:
            hr_full = np.asarray(im.convert("RGB"), dtype=np.uint8)
        hr = _center_hr_crop(hr_full, crop_size=eval_crop_size)
        h, w = hr.shape[:2]
        lr = cv2.resize(hr, (w // 2, h // 2), interpolation=cv2.INTER_CUBIC)

        pred = predictor.predict(lr)
        bic_psnrs.append(compute_psnr(pred.bicubic_rgb, hr))
        bic_ssims.append(compute_ssim(pred.bicubic_rgb, hr))
        if pred.cnn_rgb is not None:
            cnn_psnrs.append(compute_psnr(pred.cnn_rgb, hr))
            cnn_ssims.append(compute_ssim(pred.cnn_rgb, hr))

        if lpips_meter is not None and lpips_meter.available():
            val_b = lpips_meter.compute(pred.bicubic_rgb, hr)
            if val_b is not None:
                bic_lpips.append(val_b)
            if pred.cnn_rgb is not None:
                val_c = lpips_meter.compute(pred.cnn_rgb, hr)
                if val_c is not None:
                    cnn_lpips.append(val_c)

    metrics: dict[str, Any] = {
        "num_images": len(records),
        "bicubic_psnr": round(float(np.mean(bic_psnrs)), 4),
        "bicubic_ssim": round(float(np.mean(bic_ssims)), 4),
        "cnn_psnr": round(float(np.mean(cnn_psnrs)), 4) if cnn_psnrs else None,
        "cnn_ssim": round(float(np.mean(cnn_ssims)), 4) if cnn_ssims else None,
    }
    if bic_lpips:
        metrics["bicubic_lpips"] = round(float(np.mean(bic_lpips)), 4)
    if cnn_lpips:
        metrics["cnn_lpips"] = round(float(np.mean(cnn_lpips)), 4)
    if metrics["cnn_psnr"] is not None:
        metrics["psnr_gain_over_bicubic"] = round(metrics["cnn_psnr"] - metrics["bicubic_psnr"], 4)
        metrics["ssim_gain_over_bicubic"] = round(metrics["cnn_ssim"] - metrics["bicubic_ssim"], 4)
    return metrics


def train_restoration_model(
    project_root: Path,
    manifest_path: Path,
    epochs: int = 25,
    batch_size: int = 8,
    hr_patch_size: int = 128,
    patches_per_image: int = 16,
    learning_rate: float = 2e-4,
    base_channels: int = 48,
    num_residual_blocks: int = 8,
    seed: int = 42,
    prefer_gpu: bool = True,
    version: str = "1.0.0",
) -> dict[str, Any]:
    """Train ResidualSRNet with AMP, save best checkpoint, evaluate on test split, and register."""
    set_global_seed(seed)
    root = Path(project_root).resolve()
    records = read_manifest_jsonl(Path(manifest_path))
    verify_no_source_leakage(records)

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split == "val"]
    test_recs = [r for r in records if r.split == "test"]
    if not train_recs or not val_recs or not test_recs:
        raise ValueError("Manifest must contain non-empty train, val, and test splits.")

    device = torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_ds = SRPatchDataset(
        root,
        train_recs,
        hr_patch_size=hr_patch_size,
        patches_per_image=patches_per_image,
        seed=seed,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=use_amp)

    arch_config = {
        "in_channels": 3,
        "base_channels": base_channels,
        "num_residual_blocks": num_residual_blocks,
        "scale_factor": 2,
    }
    model = ResidualSRNet(**arch_config).to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    ckpt_rel = Path("models") / "restoration" / f"residual_sr_2x_v{version}.pt"
    ckpt_path = root / ckpt_rel
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_psnr = -1.0
    history: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    # Pre-load validation crops once for fast epoch validation
    val_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for rec in val_recs:
        with Image.open(root / rec.relative_path) as im:
            hr_full = np.asarray(im.convert("RGB"), dtype=np.uint8)
        hr = _center_hr_crop(hr_full, crop_size=512)
        lr = cv2.resize(hr, (hr.shape[1] // 2, hr.shape[0] // 2), interpolation=cv2.INTER_CUBIC)
        val_pairs.append((lr, hr))

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for batch_idx, (lr_t, hr_t) in enumerate(train_loader):
            lr_t = lr_t.to(device, non_blocking=use_amp)
            hr_t = hr_t.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred = model(lr_t)
                    loss = criterion(pred, hr_t)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(lr_t)
                loss = criterion(pred, hr_t)
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item())
            batches += 1

        scheduler.step()
        avg_loss = running_loss / max(1, batches)

        model.eval()
        val_psnrs: list[float] = []
        val_ssims: list[float] = []
        bic_psnrs: list[float] = []
        with torch.no_grad():
            for lr_np, hr_np in val_pairs:
                inp = torch.from_numpy(lr_np).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
                out = model(inp).squeeze(0).permute(1, 2, 0).cpu().numpy()
                sr_np = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
                bic_np = bicubic_upscale_2x(lr_np)
                val_psnrs.append(compute_psnr(sr_np, hr_np))
                val_ssims.append(compute_ssim(sr_np, hr_np))
                bic_psnrs.append(compute_psnr(bic_np, hr_np))

        mean_val_psnr = float(np.mean(val_psnrs))
        mean_val_ssim = float(np.mean(val_ssims))
        mean_bic_psnr = float(np.mean(bic_psnrs))
        history.append(
            {
                "epoch": epoch,
                "train_l1_loss": round(avg_loss, 6),
                "val_psnr": round(mean_val_psnr, 4),
                "val_ssim": round(mean_val_ssim, 4),
                "val_bicubic_psnr": round(mean_bic_psnr, 4),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            }
        )
        print(
            f"[Restoration][Epoch {epoch}/{epochs}] loss={avg_loss:.5f} "
            f"val_psnr={mean_val_psnr:.3f} (bicubic={mean_bic_psnr:.3f}) val_ssim={mean_val_ssim:.4f}",
            flush=True,
        )

        if mean_val_psnr > best_val_psnr:
            best_val_psnr = mean_val_psnr
            torch.save(
                {
                    "version": version,
                    "arch_config": arch_config,
                    "state_dict": model.state_dict(),
                    "best_val_psnr": best_val_psnr,
                    "best_val_ssim": mean_val_ssim,
                    "epoch": epoch,
                    "seed": seed,
                },
                ckpt_path,
            )

    duration_sec = time.perf_counter() - start_time
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Reload best checkpoint from disk and evaluate on held-out test set
    best_predictor = RestorationPredictor(ckpt_path, prefer_gpu=(device.type == "cuda"))
    test_metrics = evaluate_restoration_split(root, test_recs, best_predictor, eval_crop_size=512, compute_lpips_flag=True)

    registry = ModelRegistry(root)
    entry = ModelRegistryEntry(
        model_id="restoration_srcnn_2x",
        model_name="2x Residual Super-Resolution CNN",
        task="restoration",
        architecture="ResidualSRNet (2x PixelShuffle + Bicubic Residual)",
        version=version,
        dataset_version="DIV2K_HR_subset_60",
        training_config={
            "epochs": epochs,
            "batch_size": batch_size,
            "hr_patch_size": hr_patch_size,
            "patches_per_image": patches_per_image,
            "learning_rate": learning_rate,
            "seed": seed,
            "amp": use_amp,
            **arch_config,
        },
        checkpoint_path=ckpt_rel.as_posix(),
        evaluation_metrics=test_metrics,
        trained_at_utc=ExperimentRecord(
            experiment_id="tmp", task="restoration", model_id="restoration_srcnn_2x", version=version, dataset_version="DIV2K", device=str(device)
        ).created_at_utc,
        status="ready",
        notes="Trained on DIV2K HR source-split train/val; evaluated on held-out test split.",
    )
    registered = registry.register(entry)

    exp_store = ExperimentStore(root)
    exp = ExperimentRecord(
        experiment_id=f"restoration_v{version}_{int(time.time())}",
        task="restoration",
        model_id="restoration_srcnn_2x",
        version=version,
        dataset_version="DIV2K_HR_subset_60",
        device=str(device),
        config=entry.training_config,
        history=history,
        test_metrics=test_metrics,
        checkpoint_path=ckpt_rel.as_posix(),
        duration_sec=round(duration_sec, 2),
        status="completed",
    )
    exp_store.append(exp)

    report = {
        "model": registered.model_dump(),
        "test_metrics": test_metrics,
        "duration_sec": round(duration_sec, 2),
        "best_val_psnr": round(best_val_psnr, 4),
    }
    report_path = root / "reports" / "restoration_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train 2x ResidualSRNet restoration model.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--manifest", type=Path, default=Path("datasets/manifests/div2k_restoration/dataset_manifest.jsonl"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hr-patch-size", type=int, default=128)
    parser.add_argument("--patches-per-image", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--version", type=str, default="1.0.0")
    args = parser.parse_args()

    manifest = args.manifest if args.manifest.is_absolute() else args.project_root / args.manifest
    result = train_restoration_model(
        project_root=args.project_root,
        manifest_path=manifest,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hr_patch_size=args.hr_patch_size,
        patches_per_image=args.patches_per_image,
        learning_rate=args.lr,
        seed=args.seed,
        prefer_gpu=not args.cpu,
        version=args.version,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
