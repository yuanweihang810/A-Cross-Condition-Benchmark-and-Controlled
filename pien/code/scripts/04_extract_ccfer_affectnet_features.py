#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.features import extract_convnext_features


if __name__ == "__main__":
    checkpoint = PROJECT_ROOT / "checkpoints/affectnet_convnext/best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    # The feature route uses the exact pure-convolution trunk trained on
    # AffectNet, discarding only the 8-class linear head.
    from torchvision.models import convnext_tiny

    model = convnext_tiny(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, 8)
    model.load_state_dict(state["model"])
    model.classifier[-1] = torch.nn.Identity()
    device = torch.device("cuda")
    model = model.to(device).eval()

    # Reuse the manifest/feature extraction plumbing with the trained trunk.
    import csv
    from collections import defaultdict
    from pien.features import extract_split

    manifests = PROJECT_ROOT / "data/manifests/manifest_all.csv"
    with manifests.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_split = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    output_dir = PROJECT_ROOT / "data/features/convnext_tiny_affectnet"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "backbone": "ConvNeXt-Tiny pure convolution, AffectNet8 fine-tuned",
        "self_attention": False,
        "feature_dim": 768,
        "splits": {},
    }
    for split in ("train", "val", "test"):
        result = extract_split(
            model,
            by_split[split],
            PROJECT_ROOT / "data/extracted/main",
            device,
        )
        import numpy as np

        np.savez_compressed(output_dir / f"{split}.npz", **result)
        summary["splits"][split] = {
            "views": len(by_split[split]),
            "instances": len(set(result["instance_ids"])),
        }
    (output_dir / "feature_metadata.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
