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
    if (p / "data/affectnet8/metadata.csv").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.external_active import generate_external_active_split


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--output-name", default=None)
    args = parser.parse_args()
    result = generate_external_active_split(
        PROJECT_ROOT,
        args.split,
        batch_size=args.batch_size,
        max_per_class=args.max_per_class,
        output_split_name=args.output_name,
    )
    print(json.dumps(result, indent=2))
