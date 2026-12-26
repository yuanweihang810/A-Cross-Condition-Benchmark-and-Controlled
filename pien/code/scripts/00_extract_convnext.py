#!/usr/bin/env python3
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

from pien.features import extract_convnext_features


if __name__ == "__main__":
    summary = extract_convnext_features(PROJECT_ROOT)
    print(json.dumps(summary, indent=2))
