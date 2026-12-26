from __future__ import annotations

import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models import convnext_tiny
from torchvision.transforms import (
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)

from .affectnet import IMAGENET_MEAN, IMAGENET_STD


CCFER_CLASSES = ["angry", "disgust", "fear", "happy", "natural", "sad", "surprise"]
CCFER_TO_INDEX = {name: index for index, name in enumerate(CCFER_CLASSES)}


class CCFERViews(Dataset):
    def __init__(self, rows: list[dict], image_root: Path, training: bool):
        self.rows = rows
        self.image_root = image_root
        normalize = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        transforms = []
        if training:
            transforms.extend(
                [
                    RandomResizedCrop(224, scale=(0.9, 1.0)),
                    RandomHorizontalFlip(),
                ]
            )
        else:
            transforms.append(Resize((224, 224)))
        transforms.extend([ToTensor(), normalize])
        self.transform = Compose(transforms)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(self.image_root / row["relative_path"]).convert("RGB")
        return self.transform(image), CCFER_TO_INDEX[row["class"]]


@torch.no_grad()
def evaluate_ccfer(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    model.eval()
    labels = []
    predictions = []
    losses = []
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss = F.cross_entropy(logits, target)
        losses.append(float(loss))
        labels.extend(target.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(np.mean(np.asarray(labels) == np.asarray(predictions))),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
    }


def finetune_ccfer_convnext(
    project_root: Path,
    epochs: int = 5,
    batch_size: int = 128,
    backbone_lr: float = 1e-4,
    head_lr: float = 5e-4,
    seed: int = 0,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    manifest = project_root / "data/manifests/manifest_all.csv"
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    splits = defaultdict(list)
    for row in rows:
        splits[row["split"]].append(row)
    image_root = project_root / "data/extracted/main"
    train_data = CCFERViews(splits["train"], image_root, training=True)
    val_data = CCFERViews(splits["val"], image_root, training=False)
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )
    model = convnext_tiny(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, 8)
    source = project_root / "checkpoints/affectnet_convnext/best.pt"
    source_state = torch.load(source, map_location="cpu", weights_only=False)
    model.load_state_dict(source_state["model"])
    model.classifier[-1] = torch.nn.Linear(in_features, 7)
    model = model.to(device)
    head_parameters = list(model.classifier.parameters())
    head_ids = {id(parameter) for parameter in head_parameters}
    backbone_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in head_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": backbone_lr},
            {"params": head_parameters, "lr": head_lr},
        ],
        weight_decay=0.03,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=backbone_lr * 0.05
    )
    output_dir = project_root / "checkpoints/ccfer_convnext"
    output_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    history = []
    started = time.time()
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch_index, (images, target) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss = F.cross_entropy(logits, target, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if batch_index % 50 == 0:
                print(
                    f"[ccfer-conv] epoch={epoch+1}/{epochs} batch={batch_index}/{len(train_loader)} "
                    f"loss={np.mean(losses[-50:]):.4f}",
                    flush=True,
                )
        scheduler.step()
        validation = evaluate_ccfer(model, val_loader, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "validation": validation,
            "elapsed": time.time() - started,
        }
        history.append(record)
        print(f"[ccfer-conv] {json.dumps(record)}", flush=True)
        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            torch.save(
                {"model": model.state_dict(), "epoch": epoch + 1, "validation": validation},
                output_dir / "best.pt",
            )
    summary = {
        "source": "AffectNet ConvNeXt-Tiny classifier",
        "target": "CC-FER cleaned train views; source-group validation",
        "epochs": epochs,
        "best_validation_macro_f1": best_f1,
        "history": history,
        "elapsed_seconds": time.time() - started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
