#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.models import convnext_tiny

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.affectnet import AffectNetDataset
from pien.training import ece_score


if __name__ == "__main__":
    root = PROJECT_ROOT / "data/affectnet8"
    checkpoint = PROJECT_ROOT / "checkpoints/affectnet_convnext/best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = convnext_tiny(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 8)
    model.load_state_dict(state["model"])
    device = torch.device("cuda")
    model = model.to(device).eval()
    data = AffectNetDataset(root, "test", training=False)
    loader = DataLoader(data, batch_size=128, shuffle=False, num_workers=8, pin_memory=True)
    labels = []
    probabilities = []
    with torch.no_grad():
        for images, target in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images)
            probabilities.append(torch.softmax(logits.float(), dim=1).cpu())
            labels.append(target)
    labels = torch.cat(labels).numpy()
    probabilities = torch.cat(probabilities).numpy()
    prediction = probabilities.argmax(axis=1)
    one_hot = np.eye(8)[labels]
    result = {
        "checkpoint_epoch_selected_on_validation": state["epoch"],
        "test_instances": len(labels),
        "accuracy": float((prediction == labels).mean()),
        "macro_f1": float(f1_score(labels, prediction, average="macro")),
        "per_class_f1": f1_score(
            labels, prediction, average=None, labels=np.arange(8)
        ).tolist(),
        "nll": float(
            -np.log(
                np.clip(probabilities[np.arange(len(labels)), labels], 1e-8, 1.0)
            ).mean()
        ),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "ece_15bin": ece_score(labels, probabilities),
        "confusion_matrix": confusion_matrix(labels, prediction).tolist(),
    }
    output = PROJECT_ROOT / "results/pien/affectnet_test_metrics.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
