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

from pien.affectnet import pretrain_affectnet


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    result = pretrain_affectnet(
        PROJECT_ROOT,
        Path(args.dataset_root),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
    print(json.dumps(result, indent=2))
