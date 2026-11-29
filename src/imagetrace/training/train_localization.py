"""Training and evaluation pipeline for CompactUNet tampering localization."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from imagetrace.config import set_global_seed
from imagetrace.data.manifest import ManifestRecord, read_manifest_jsonl
from imagetrace.data.splits import verify_no_source_leakage
from imagetrace.evaluation.metrics_localization import BCEDiceLoss, compute_localization_metrics
from imagetrace.models.classifier.inference import IMAGENET_MEAN, IMAGENET_STD
from imagetrace.models.localization.inference import LocalizationPredictor
from imagetrace.models.localization.network import CompactUNet, ResNet18UNet
from imagetrace.models.registry import ModelRegistry, ModelRegistryEntry
from imagetrace.training.experiments import ExperimentRecord, ExperimentStore


class TamperingMaskDataset(Dataset):
    """Dataset of tampered images with verified aligned binary masks (and authentic zero masks if included)."""

    def __init__(
        self,
        project_root: Path,
        records: list[ManifestRecord],
        input_size: int = 256,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.input_size = int(input_size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.records = [r for r in records if r.mask_path is not None and (self.project_root / r.mask_path).is_file()]
        if not self.records:
            raise ValueError("No records with valid mask_path found for localization training.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[index]
        assert rec.mask_path is not None
        with Image.open(self.project_root / rec.relative_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(self.project_root / rec.mask_path) as m:
            mask = np.asarray(m.convert("L"), dtype=np.uint8)

        if mask.shape[:2] != rgb.shape[:2]:
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        rgb_r = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        mask_r = cv2.resize(mask, (self.input_size, self.input_size), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            rng = np.random.default_rng(self.seed + index + int(time.time() * 1000) % 10000)
            if rng.random() < 0.5:
                rgb_r = np.fliplr(rgb_r).copy()
                mask_r = np.fliplr(mask_r).copy()
            if rng.random() < 0.5:
                rgb_r = np.flipud(rgb_r).copy()
                mask_r = np.flipud(mask_r).copy()

        normed = (rgb_r.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(normed).permute(2, 0, 1)
        mask_bin = (mask_r > 127).astype(np.float32)
        mask_t = torch.from_numpy(mask_bin).unsqueeze(0)
        return img_t, mask_t


def _evaluate_localization(
    model: CompactUNet,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    ious: list[float] = []
    dices: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []

    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
            gts = y.numpy()
            for idx in range(probs.shape[0]):
                m = compute_localization_metrics(probs[idx, 0], gts[idx, 0])
                ious.append(m["iou"])
                dices.append(m["dice"])
                precisions.append(m["pixel_precision"])
                recalls.append(m["pixel_recall"])

    return {
        "num_samples": len(ious),
        "iou": round(float(np.mean(ious)), 4),
        "dice": round(float(np.mean(dices)), 4),
        "pixel_precision": round(float(np.mean(precisions)), 4),
        "pixel_recall": round(float(np.mean(recalls)), 4),
    }


def train_localization_model(
    project_root: Path,
    manifest_path: Path,
    architecture: str = "resnet18_unet",
    epochs: int = 20,
    batch_size: int = 8,
    input_size: int = 256,
    base_channels: int = 32,
    learning_rate: float = 3e-4,
    seed: int = 42,
    prefer_gpu: bool = True,
    version: str = "1.0.0",
) -> dict[str, Any]:
    """Train localization U-Net on aligned ground-truth masks, evaluate on test split, and register."""
    set_global_seed(seed)
    root = Path(project_root).resolve()
    records = read_manifest_jsonl(Path(manifest_path))
    verify_no_source_leakage(records)

    mask_records = [r for r in records if r.mask_path is not None and r.parameters.get("has_nonzero_mask")]
    train_recs = [r for r in mask_records if r.split == "train"]
    val_recs = [r for r in mask_records if r.split == "val"]
    test_recs = [r for r in mask_records if r.split == "test"]
    if not train_recs or not val_recs or not test_recs:
        raise ValueError("Mask manifest must contain non-empty train, val, and test splits.")

    device = torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_ds = TamperingMaskDataset(root, train_recs, input_size=input_size, augment=True, seed=seed)
    val_ds = TamperingMaskDataset(root, val_recs, input_size=input_size, augment=False, seed=seed)
    test_ds = TamperingMaskDataset(root, test_recs, input_size=input_size, augment=False, seed=seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_amp)

    arch_key = architecture.lower()
    arch_config = {
        "architecture": arch_key,
        "in_channels": 3,
        "out_channels": 1,
        "base_channels": base_channels,
        "input_size": input_size,
    }
    if arch_key == "resnet18_unet":
        model: nn.Module = ResNet18UNet(out_channels=1, pretrained=True).to(device)
    else:
        model = CompactUNet(in_channels=3, out_channels=1, base_channels=base_channels).to(device)
    criterion = BCEDiceLoss(bce_weight=0.35, dice_weight=0.65, pos_weight=4.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    ckpt_rel = Path("models") / "localization" / f"{arch_key}_v{version}.pt"
    ckpt_path = root / ckpt_rel
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_dice = -1.0
    history: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=use_amp)
            y = y.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
            running_loss += float(loss.item())
            batches += 1

        scheduler.step()
        avg_loss = running_loss / max(1, batches)
        val_metrics = _evaluate_localization(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "val_dice": val_metrics["dice"],
                "val_iou": val_metrics["iou"],
            }
        )
        print(
            f"[Localization][Epoch {epoch}/{epochs}] loss={avg_loss:.4f} "
            f"val_dice={val_metrics['dice']:.4f} val_iou={val_metrics['iou']:.4f}",
            flush=True,
        )

        if val_metrics["dice"] >= best_val_dice:
            best_val_dice = val_metrics["dice"]
            torch.save(
                {
                    "version": version,
                    "arch_config": arch_config,
                    "state_dict": model.state_dict(),
                    "best_val_dice": best_val_dice,
                    "epoch": epoch,
                    "seed": seed,
                },
                ckpt_path,
            )

    duration_sec = time.perf_counter() - start_time
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_predictor = LocalizationPredictor(ckpt_path, prefer_gpu=(device.type == "cuda"))
    assert best_predictor.model is not None
    test_metrics = _evaluate_localization(best_predictor.model, test_loader, best_predictor.device)

    arch_label = (
        "ResNet18UNet (Pretrained Encoder + U-Net Decoder)"
        if arch_key == "resnet18_unet"
        else "CompactUNet (Pixel-level Mask Probability)"
    )
    registry = ModelRegistry(root)
    entry = ModelRegistryEntry(
        model_id="localization_unet",
        model_name="Tampering Localization U-Net",
        task="localization",
        architecture=arch_label,
        version=version,
        dataset_version="forensic_combined_masks_v1",
        training_config={
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "amp": use_amp,
            **arch_config,
        },
        checkpoint_path=ckpt_rel.as_posix(),
        evaluation_metrics=test_metrics,
        trained_at_utc=ExperimentRecord(
            experiment_id="tmp",
            task="localization",
            model_id="localization_unet",
            version=version,
            dataset_version="forensic_combined_masks_v1",
            device=str(device),
        ).created_at_utc,
        status="ready",
        notes="Trained exclusively on samples with verified aligned pixel-level tampering masks.",
    )
    registered = registry.register(entry)

    exp_store = ExperimentStore(root)
    exp = ExperimentRecord(
        experiment_id=f"localization_unet_v{version}_{int(time.time())}",
        task="localization",
        model_id="localization_unet",
        version=version,
        dataset_version="forensic_combined_masks_v1",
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
        "best_val_dice": round(best_val_dice, 4),
    }
    report_path = root / "reports" / "localization_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train CompactUNet tampering localization model.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--manifest", type=Path, default=Path("datasets/manifests/forensic_combined/dataset_manifest.jsonl"))
    parser.add_argument("--architecture", choices=["compact_unet", "resnet18_unet"], default="resnet18_unet")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--version", type=str, default="1.0.0")
    args = parser.parse_args()

    manifest = args.manifest if args.manifest.is_absolute() else args.project_root / args.manifest
    result = train_localization_model(
        project_root=args.project_root,
        manifest_path=manifest,
        architecture=args.architecture,
        epochs=args.epochs,
        batch_size=args.batch_size,
        input_size=args.input_size,
        learning_rate=args.lr,
        seed=args.seed,
        prefer_gpu=not args.cpu,
        version=args.version,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
