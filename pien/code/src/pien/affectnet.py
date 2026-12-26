from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.transforms import (
    ColorJitter,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class AffectNetDataset(Dataset):
    def __init__(self, root: Path, split: str, training: bool):
        with (root / "metadata.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            self.rows = [
                row for row in csv.DictReader(handle) if row["split"] == split
            ]
        self.root = root
        self.training = training
        normalize = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        if training:
            self.transform = Compose(
                [
                    RandomResizedCrop(224, scale=(0.75, 1.0)),
                    RandomHorizontalFlip(),
                    ColorJitter(
                        brightness=0.15,
                        contrast=0.15,
                        saturation=0.08,
                        hue=0.02,
                    ),
                    ToTensor(),
                    normalize,
                ]
            )
        else:
            self.transform = Compose(
                [Resize((224, 224)), ToTensor(), normalize]
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(self.root / row["file"]).convert("RGB")
        return self.transform(image), int(row["label"])


def build_classifier() -> torch.nn.Module:
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, 8)
    return model


@torch.no_grad()
def evaluate_classifier(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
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
        losses.append(float(loss.item()))
        labels.extend(target.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(np.mean(np.asarray(labels) == np.asarray(predictions))),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
    }


def pretrain_affectnet(
    project_root: Path,
    dataset_root: Path,
    epochs: int = 5,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    seed: int = 0,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    train_data = AffectNetDataset(dataset_root, "train", training=True)
    val_data = AffectNetDataset(dataset_root, "val", training=False)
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
    model = build_classifier().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.05
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=learning_rate * 0.02
    )
    output_dir = project_root / "checkpoints/affectnet_convnext"
    output_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    history = []
    started = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batches = 0
        for images, target in train_loader:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss = F.cross_entropy(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
            if batches % 50 == 0:
                print(
                    f"[affectnet] epoch={epoch+1}/{epochs} batch={batches}/{len(train_loader)} "
                    f"loss={total_loss/batches:.4f}",
                    flush=True,
                )
        scheduler.step()
        validation = evaluate_classifier(model, val_loader, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(1, batches),
            "validation": validation,
            "elapsed": time.time() - started,
        }
        history.append(record)
        print(f"[affectnet] {json.dumps(record)}", flush=True)
        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "validation": validation,
                },
                output_dir / "best.pt",
            )
    summary = {
        "dataset": "AffectNet 8-class balanced native224",
        "split": "train=30200 val=651; test untouched",
        "seed": seed,
        "epochs": epochs,
        "best_validation_macro_f1": best_f1,
        "history": history,
        "elapsed_seconds": time.time() - started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
