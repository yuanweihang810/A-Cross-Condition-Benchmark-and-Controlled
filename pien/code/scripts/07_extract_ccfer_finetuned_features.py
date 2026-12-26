#!/usr/bin/env python3
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.models import convnext_tiny

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.features import extract_split


if __name__ == "__main__":
    state = torch.load(
        PROJECT_ROOT / "checkpoints/ccfer_convnext/best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = convnext_tiny(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, 7)
    model.load_state_dict(state["model"])
    model.classifier[-1] = torch.nn.Identity()
    device = torch.device("cuda")
    model = model.to(device).eval()
    with (PROJECT_ROOT / "data/manifests/manifest_all.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    splits = defaultdict(list)
    for row in rows:
        splits[row["split"]].append(row)
    output_dir = PROJECT_ROOT / "data/features/convnext_tiny_ccfer"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "backbone": "ConvNeXt-Tiny pure convolution, AffectNet -> CC-FER fine-tune",
        "self_attention": False,
        "feature_dim": 768,
        "splits": {},
    }
    for split in ("train", "val", "test"):
        result = extract_split(
            model,
            splits[split],
            PROJECT_ROOT / "data/extracted/main",
            device,
        )
        np.savez_compressed(output_dir / f"{split}.npz", **result)
        summary["splits"][split] = {
            "views": len(splits[split]),
            "instances": len(set(result["instance_ids"])),
        }
    (output_dir / "feature_metadata.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
