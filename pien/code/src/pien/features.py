from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.transforms import Compose, Normalize, Resize, ToTensor


CLASSES = ["angry", "disgust", "fear", "happy", "natural", "sad", "surprise"]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}


class ViewDataset(Dataset):
    def __init__(self, rows: list[dict], image_root: Path):
        self.rows = rows
        self.image_root = image_root
        self.transform = Compose(
            [
                Resize((224, 224)),
                ToTensor(),
                Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(self.image_root / row["relative_path"]).convert("RGB")
        return self.transform(image), index


def build_convnext_extractor(pretrained: bool = True) -> torch.nn.Module:
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
    model = convnext_tiny(weights=weights)
    # classifier = [AdaptiveAvgPool, Flatten, LayerNorm, Linear]. Replacing the
    # final linear layer keeps the pure-convolution trunk and its 768-d pooled
    # representation while using no self-attention.
    model.classifier[-1] = torch.nn.Identity()
    return model


@torch.no_grad()
def extract_split(
    model: torch.nn.Module,
    rows: list[dict],
    image_root: Path,
    device: torch.device,
    batch_size: int = 128,
    workers: int = 8,
) -> dict[str, np.ndarray]:
    dataset = ViewDataset(rows, image_root)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    features = torch.empty((len(rows), 768), dtype=torch.float16, device="cpu")
    offset = 0
    start = time.time()
    for batch_index, (images, indices) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(images)
        features[indices] = output.float().cpu().to(torch.float16)
        offset += len(indices)
        if batch_index % 20 == 0:
            elapsed = time.time() - start
            print(
                f"  batch={batch_index}/{len(loader)} rows={offset}/{len(rows)} "
                f"seconds={elapsed:.1f}",
                flush=True,
            )
    return {
        "features": features.numpy(),
        "keys": np.asarray([row["file_id"] for row in rows]),
        "instance_ids": np.asarray([row["instance_id"] for row in rows]),
        "labels": np.asarray(
            [CLASS_TO_INDEX[row["class"]] for row in rows], dtype=np.int16
        ),
    }


def extract_convnext_features(project_root: Path) -> dict:
    manifest_dir = project_root / "data/manifests"
    image_root = project_root / "data/extracted/main"
    output_dir = project_root / "data/features/convnext_tiny_imagenet"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (manifest_dir / "manifest_all.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        all_rows = list(csv.DictReader(handle))
    split_rows: dict[str, list[dict]] = defaultdict(list)
    for row in all_rows:
        split_rows[row["split"]].append(row)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_convnext_extractor(pretrained=True).to(device).eval()
    started = time.time()
    summary = {
        "backbone": "torchvision convnext_tiny IMAGENET1K_V1",
        "self_attention": False,
        "feature_dim": 768,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "splits": {},
    }
    for split in ("train", "val", "test"):
        rows = split_rows[split]
        print(f"[convnext] split={split} rows={len(rows)}", flush=True)
        result = extract_split(model, rows, image_root, device)
        np.savez_compressed(output_dir / f"{split}.npz", **result)
        summary["splits"][split] = {
            "views": len(rows),
            "instances": len(set(result["instance_ids"])),
        }
    summary["elapsed_seconds"] = time.time() - started
    (output_dir / "feature_metadata.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
