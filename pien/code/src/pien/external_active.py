from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.models import convnext_tiny
from torchvision.transforms.functional import (
    adjust_brightness,
    adjust_contrast,
    affine,
    gaussian_blur,
    normalize,
    resize,
    to_tensor,
)


ACTION_NAMES = ("dark", "bright", "lowres")
# AffectNet order: anger, disgust, fear, happy, sad, surprise, neutral, contempt
# CC-FER order: angry, disgust, fear, happy, natural, sad, surprise
AFFECTNET_TO_CCFER = {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 6, 6: 4}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def deterministic_action_view(image: Image.Image, action: int, replicate: int, key: str):
    digest = hashlib.sha256(
        f"{key}|{ACTION_NAMES[action]}|{replicate}".encode("utf-8")
    ).digest()
    rng = random.Random(int.from_bytes(digest[:8], "little"))
    image = resize(image.convert("RGB"), [224, 224])
    tensor = to_tensor(image)
    angle = rng.uniform(-11.0, 11.0)
    max_translate = 0.08 * 224.0
    translate = [
        rng.uniform(-max_translate, max_translate),
        rng.uniform(-max_translate, max_translate),
    ]
    scale = rng.uniform(0.95, 1.05)
    tensor = affine(
        tensor,
        angle=angle,
        translate=translate,
        scale=scale,
        shear=[0.0, 0.0],
        interpolation=InterpolationMode.BILINEAR,
        fill=0.0,
    )
    if action == 0:  # weak / dark
        tensor = adjust_brightness(tensor, rng.uniform(0.60, 0.90))
        tensor = adjust_contrast(tensor, rng.uniform(0.80, 1.00))
    elif action == 1:  # strong / bright
        tensor = adjust_brightness(tensor, rng.uniform(1.10, 1.40))
        tensor = adjust_contrast(tensor, rng.uniform(1.00, 1.30))
    else:  # nominal lowres code token: Gaussian blur / low-Laplacian stratum
        tensor = gaussian_blur(tensor, kernel_size=[31, 31], sigma=[4.0, 4.0])
    return normalize(tensor.clamp(0.0, 1.0), IMAGENET_MEAN, IMAGENET_STD)


class ExternalActiveDataset(Dataset):
    def __init__(self, root: Path, split: str, max_per_class: int | None = None):
        self.root = root
        with (root / "metadata.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.rows = [
            row
            for row in rows
            if row["split"] == split and int(row["label"]) in AFFECTNET_TO_CCFER
        ]
        if max_per_class is not None:
            counts = {}
            selected = []
            for row in self.rows:
                mapped = AFFECTNET_TO_CCFER[int(row["label"])]
                counts.setdefault(mapped, 0)
                if counts[mapped] < max_per_class:
                    selected.append(row)
                    counts[mapped] += 1
            self.rows = selected
        self.specs = []
        for instance_index, row in enumerate(self.rows):
            for action in range(3):
                for replicate in range(5):
                    self.specs.append(
                        (
                            instance_index,
                            action,
                            replicate,
                            str(self.root / row["file"]),
                            row["file"],
                        )
                    )

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, index):
        instance, action, replicate, path, key = self.specs[index]
        with Image.open(path) as image:
            tensor = deterministic_action_view(image, action, replicate, key)
        return tensor, instance, action, replicate


def generate_external_active_split(
    project_root: Path,
    split: str,
    batch_size: int = 128,
    max_per_class: int | None = None,
    output_split_name: str | None = None,
):
    affectnet_root = project_root / "data/affectnet8"
    dataset = ExternalActiveDataset(
        affectnet_root, split, max_per_class=max_per_class
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )
    source_state = torch.load(
        project_root / "checkpoints/affectnet_convnext/best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = convnext_tiny(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 8)
    model.load_state_dict(source_state["model"])
    model.classifier[-1] = torch.nn.Identity()
    device = torch.device("cuda")
    model = model.to(device).eval()
    instance_count = len(dataset.rows)
    features = torch.empty(
        (instance_count, 3, 5, 768), dtype=torch.float16, device="cpu"
    )
    started = time.time()
    completed = 0
    with torch.no_grad():
        for batch_index, (images, instance, action, replicate) in enumerate(
            loader, 1
        ):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(images)
            output = output.float().cpu().to(torch.float16)
            for item in range(len(instance)):
                features[
                    int(instance[item]),
                    int(action[item]),
                    int(replicate[item]),
                ] = output[item]
            completed += len(instance)
            if batch_index % 25 == 0:
                print(
                    f"[external-active] split={split} batch={batch_index}/{len(loader)} "
                    f"views={completed}/{len(dataset)} elapsed={time.time()-started:.1f}s",
                    flush=True,
                )
    labels = np.asarray(
        [AFFECTNET_TO_CCFER[int(row["label"])] for row in dataset.rows],
        dtype=np.int64,
    )
    instance_ids = np.asarray(
        ["affectnet::" + Path(row["file"]).stem for row in dataset.rows]
    )
    output_dir = project_root / "data/features/affectnet_active"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_split_name = output_split_name or split
    output_path = output_dir / f"{output_split_name}.npz"
    np.savez_compressed(
        output_path,
        features=features.numpy(),
        labels=labels,
        instance_ids=instance_ids,
    )
    summary = {
        "source_split": split,
        "max_per_class": max_per_class,
        "instances": instance_count,
        "views_per_instance": 15,
        "actions": list(ACTION_NAMES),
        "replicates_per_action": 5,
        "excluded_affectnet_class": "contempt (label 7)",
        "label_mapping": {
            "AffectNet": ["anger", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
            "CC-FER": ["angry", "disgust", "fear", "happy", "natural", "sad", "surprise"],
        },
        "geometry": {
            "rotation_deg": [-11, 11],
            "translation_fraction": [-0.08, 0.08],
            "scale": [0.95, 1.05],
            "independent_draw_per_view": True,
        },
        "imaging": {
            "dark": {"brightness": [0.60, 0.90], "contrast": [0.80, 1.00]},
            "bright": {"brightness": [1.10, 1.40], "contrast": [1.00, 1.30]},
            "lowres": {"gaussian_kernel": 31, "sigma": 4.0},
        },
        "deterministic_seed": "SHA-256(file|action|replicate)",
        "feature_backbone": "AffectNet ConvNeXt-Tiny checkpoint selected on validation",
        "elapsed_seconds": time.time() - started,
    }
    (output_dir / f"{output_split_name}_generation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
