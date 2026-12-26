#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.ccfer_finetune import finetune_ccfer_convnext


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    args = parser.parse_args()
    summary = finetune_ccfer_convnext(
        PROJECT_ROOT,
        epochs=args.epochs,
        batch_size=args.batch_size,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
    )
    print(json.dumps(summary, indent=2))
