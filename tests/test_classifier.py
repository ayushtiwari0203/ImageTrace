"""Tests for manipulation classifier network, metrics, inconclusive state, and checkpoint inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from imagetrace.evaluation.metrics_classifier import (
    compute_classification_metrics,
    interpret_manipulation_probability,
)
from imagetrace.models.classifier.inference import ClassifierPredictor
from imagetrace.models.classifier.network import ManipulationClassifierNet


def test_classifier_metrics_and_inconclusive_band() -> None:
    metrics = compute_classification_metrics(
        y_true=[0, 0, 1, 1],
        y_prob_manipulated=[0.1, 0.2, 0.85, 0.9],
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]

    assert interpret_manipulation_probability(0.50) == ("inconclusive", 0.50)
    assert interpret_manipulation_probability(0.15)[0] == "authentic"
    assert interpret_manipulation_probability(0.85)[0] == "manipulated"


def test_classifier_checkpoint_and_cpu_inference(tmp_path: Path) -> None:
    net = ManipulationClassifierNet(backbone="resnet18", pretrained=False, dropout=0.2, num_classes=2)
    net.set_backbone_frozen(True)
    assert not any(p.requires_grad for n, p in net.backbone.named_parameters() if not n.startswith("fc"))
    assert all(p.requires_grad for n, p in net.backbone.named_parameters() if n.startswith("fc"))

    x = torch.rand(2, 3, 224, 224)
    logits = net(x)
    assert logits.shape == (2, 2)

    ckpt_path = tmp_path / "cls.pt"
    torch.save(
        {
            "version": "test-cls-1",
            "arch_config": {"backbone": "resnet18", "dropout": 0.2, "num_classes": 2, "input_size": 224},
            "state_dict": net.state_dict(),
        },
        ckpt_path,
    )

    img = np.random.default_rng(11).integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    pred = ClassifierPredictor(ckpt_path, prefer_gpu=False).predict(img)
    assert pred.status == "completed"
    assert pred.predicted_class in {"authentic", "manipulated", "inconclusive"}
    assert pred.probabilities is not None
    assert abs((pred.probabilities["authentic"] + pred.probabilities["manipulated"]) - 1.0) < 1e-4

    missing_pred = ClassifierPredictor(None, prefer_gpu=False).predict(img)
    assert missing_pred.status == "model_unavailable"
    assert missing_pred.predicted_class is None
