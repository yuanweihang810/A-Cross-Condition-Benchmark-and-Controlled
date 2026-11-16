# -*- coding: utf-8 -*-
"""Check CALE/CC-FER counts, condition assignment, and instance split."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from cale_data import (CLASSES, CONDITIONS, build_condition_map,
                       scan_instances, split_instances)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default="data/CALE/data_aligned")
    p.add_argument("--cache", type=str, default="cale_conditions.json")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    root = Path(args.root)
    cache = Path(args.cache)
    instances = scan_instances(root)
    print("instances", len(instances))
    print("per class", Counter(x["class"] for x in instances))
    cond = build_condition_map(instances, cache)
    print("condition counts", Counter(cond.values()))
    print("original conditions",
          Counter(cond[str(p)] for x in instances for p in x["files"]
                  if "_original" in p.name))

    train, val, test = split_instances(instances, seed=args.seed)
    print("split instances", len(train), len(val), len(test))
    print("split images", len(train) * 20, len(val) * 20, len(test) * 20)
    print("train per class", Counter(x["class"] for x in train))


if __name__ == "__main__":
    main()
