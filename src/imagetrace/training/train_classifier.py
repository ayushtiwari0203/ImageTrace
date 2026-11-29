"""Training and evaluation pipeline for manipulation classification (ResNet18 / EfficientNet-B0)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from imagetrace.config import set_global_seed
from imagetrace.data.manifest import ManifestRecord, read_manifest_jsonl
from imagetrace.data.splits import verify_no_source_leakage
from imagetrace.evaluation.metrics_classifier import compute_classification_metrics
from imagetrace.models.classifier.inference import ClassifierPredictor, IMAGENET_MEAN, IMAGENET_STD
from imagetrace.models.classifier.network import ManipulationClassifierNet
from imagetrace.models.registry import ModelRegistry, ModelRegistryEntry
from imagetrace.training.experiments import ExperimentRecord, ExperimentStore


class ForensicClassificationDataset(Dataset):
    """Source-split dataset of authentic (0) and manipulated (1) images."""

    def __init__(
        self,
        project_root: Path,
        records: list[ManifestRecord],
        input_size: int = 224,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.records = records
        self.input_size = int(input_size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.labels = [int(r.parameters["label"]) for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rec = self.records[index]
        label = int(rec.parameters["label"])
        with Image.open(self.project_root / rec.relative_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        if self.augment:
            rng = np.random.default_rng(self.seed + index + int(time.time() * 1000) % 10000)
            if rng.random() < 0.5:
                resized = np.fliplr(resized).copy()
            if rng.random() < 0.25:
                # Mild JPEG augmentation to prevent format shortcutting
                import io
                buf = io.BytesIO()
                Image.fromarray(resized).save(buf, format="JPEG", quality=int(rng.integers(65, 96)))
                buf.seek(0)
                with Image.open(buf) as j:
                    resized = np.asarray(j.convert("RGB"), dtype=np.uint8)

        arr = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return tensor, label


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_prob: list[float] = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            y_true.extend(int(v) for v in y.numpy())
            y_prob.extend(float(v) for v in probs)
    return compute_classification_metrics(y_true, y_prob)


def train_classifier_model(
    project_root: Path,
    manifest_path: Path,
    backbone: str = "resnet18",
    epochs: int = 10,
    freeze_epochs: int = 2,
    batch_size: int = 16,
    input_size: int = 224,
    learning_rate: float = 2e-4,
    seed: int = 42,
    prefer_gpu: bool = True,
    version: str = "1.0.0",
) -> dict[str, Any]:
    """Fine-tune manipulation classifier with balanced sampling, AMP, and test evaluation."""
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

    train_ds = ForensicClassificationDataset(root, train_recs, input_size=input_size, augment=True, seed=seed)
    val_ds = ForensicClassificationDataset(root, val_recs, input_size=input_size, augment=False, seed=seed)
    test_ds = ForensicClassificationDataset(root, test_recs, input_size=input_size, augment=False, seed=seed)

    # Class-balanced sampling & loss weights
    counts = np.bincount(train_ds.labels, minlength=2).astype(np.float64)
    class_weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    sample_weights = [float(class_weights[lbl]) for lbl in train_ds.labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_amp)

    arch_config = {
        "backbone": backbone,
        "dropout": 0.3,
        "num_classes": 2,
        "input_size": input_size,
    }
    model = ManipulationClassifierNet(backbone=backbone, pretrained=True, dropout=0.3, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    model_id = "classifier_resnet18" if backbone == "resnet18" else f"classifier_{backbone}"
    ckpt_rel = Path("models") / "classification" / f"{backbone}_forensic_v{version}.pt"
    ckpt_path = root / ckpt_rel
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.set_backbone_frozen(epoch <= freeze_epochs)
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
        val_metrics = _evaluate_loader(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "val_accuracy": val_metrics["accuracy"],
                "val_f1": val_metrics["f1"],
                "val_roc_auc": val_metrics["roc_auc"],
            }
        )
        print(
            f"[Classifier:{backbone}][Epoch {epoch}/{epochs}] loss={avg_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f} val_auc={val_metrics['roc_auc']}",
            flush=True,
        )

        if val_metrics["f1"] >= best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save(
                {
                    "version": version,
                    "arch_config": arch_config,
                    "state_dict": model.state_dict(),
                    "best_val_f1": best_val_f1,
                    "epoch": epoch,
                    "seed": seed,
                },
                ckpt_path,
            )

    duration_sec = time.perf_counter() - start_time
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_predictor = ClassifierPredictor(ckpt_path, prefer_gpu=(device.type == "cuda"))
    assert best_predictor.model is not None
    test_metrics = _evaluate_loader(best_predictor.model, test_loader, best_predictor.device)

    registry = ModelRegistry(root)
    entry = ModelRegistryEntry(
        model_id=model_id,
        model_name=f"Manipulation Classifier ({backbone})",
        task="classification",
        architecture=f"{backbone} (Binary Authentic vs Manipulated)",
        version=version,
        dataset_version="forensic_combined_v1",
        training_config={
            "epochs": epochs,
            "freeze_epochs": freeze_epochs,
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
            task="classification",
            model_id=model_id,
            version=version,
            dataset_version="forensic_combined_v1",
            device=str(device),
        ).created_at_utc,
        status="ready",
        notes="Trained with class-weighted sampling on source-split authentic/tampered datasets.",
    )
    registered = registry.register(entry)

    exp_store = ExperimentStore(root)
    exp = ExperimentRecord(
        experiment_id=f"classifier_{backbone}_v{version}_{int(time.time())}",
        task="classification",
        model_id=model_id,
        version=version,
        dataset_version="forensic_combined_v1",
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
        "best_val_f1": round(best_val_f1, 4),
    }
    report_path = root / "reports" / f"classifier_{backbone}_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train manipulation classifier.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--manifest", type=Path, default=Path("datasets/manifests/forensic_combined/dataset_manifest.jsonl"))
    parser.add_argument("--backbone", choices=["resnet18", "efficientnet_b0"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--version", type=str, default="1.0.0")
    args = parser.parse_args()

    manifest = args.manifest if args.manifest.is_absolute() else args.project_root / args.manifest
    result = train_classifier_model(
        project_root=args.project_root,
        manifest_path=manifest,
        backbone=args.backbone,
        epochs=args.epochs,
        freeze_epochs=args.freeze_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        prefer_gpu=not args.cpu,
        version=args.version,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
