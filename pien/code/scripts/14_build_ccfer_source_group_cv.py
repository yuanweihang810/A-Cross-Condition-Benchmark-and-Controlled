#!/usr/bin/env python3
"""Build five source-group folds from the frozen CC-FER development pool.

The fixed 190-instance test split is excluded.  Every row in a feature bank is
one cleaned source group (instance), so StratifiedGroupKFold provides an
explicit no-cross-fold source-group guarantee while preserving class balance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists() or (p / "data/features/convnext_tiny_imagenet/train.npz").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.training import load_factor_map, load_split_bank


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()

    factor_map = load_factor_map(
        PROJECT_ROOT / "data/manifests/factor_manifest.csv"
    )
    source = (
        PROJECT_ROOT / "data/features/convnext_tiny_affectnet"
    )
    train_bank = load_split_bank(source, "train", factor_map)
    val_bank = load_split_bank(source, "val", factor_map)

    instance_ids = train_bank["instance_ids"] + val_bank["instance_ids"]
    features = np.concatenate(
        [train_bank["features"], val_bank["features"]], axis=0
    )
    labels = np.concatenate(
        [train_bank["labels"], val_bank["labels"]], axis=0
    )
    if len(set(instance_ids)) != len(instance_ids):
        raise RuntimeError("Source-group IDs overlap inside the development pool")
    if features.shape[0] != len(instance_ids) or features.shape[1:3] != (3, 5):
        raise RuntimeError(f"Unexpected feature shape: {features.shape}")

    splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    manifest = {
        "protocol": "five-fold stratified source-group CV on CC-FER development pool",
        "test_split_excluded": True,
        "n_instances": int(len(labels)),
        "n_views": int(len(labels) * 15),
        "n_classes": int(len(np.unique(labels))),
        "seed": args.seed,
        "source_train_npz_sha256": sha256(source / "train.npz"),
        "source_val_npz_sha256": sha256(source / "val.npz"),
        "folds": [],
    }

    for fold, (fit_idx, held_idx) in enumerate(
        splitter.split(
            np.zeros(len(labels)),
            labels,
            groups=np.asarray(instance_ids),
        )
    ):
        if set(np.asarray(instance_ids)[fit_idx]) & set(
            np.asarray(instance_ids)[held_idx]
        ):
            raise RuntimeError(f"Fold {fold}: source-group leakage detected")
        destination = (
            PROJECT_ROOT / "data/features" / f"ccfer_cv_f{fold}"
        )
        destination.mkdir(parents=True, exist_ok=True)
        for split, index in (("train", fit_idx), ("val", held_idx)):
            np.savez_compressed(
                destination / f"{split}.npz",
                instance_ids=np.asarray(instance_ids, dtype="U64")[index],
                features=features[index],
                labels=labels[index].astype(np.int64),
            )
        fold_record = {
            "fold": fold,
            "train_instances": int(len(fit_idx)),
            "validation_instances": int(len(held_idx)),
            "train_views": int(len(fit_idx) * 15),
            "validation_views": int(len(held_idx) * 15),
            "train_class_counts": np.bincount(
                labels[fit_idx], minlength=7
            ).tolist(),
            "validation_class_counts": np.bincount(
                labels[held_idx], minlength=7
            ).tolist(),
            "validation_instance_ids": np.asarray(instance_ids)[held_idx].tolist(),
        }
        manifest["folds"].append(fold_record)
        print(json.dumps(fold_record, ensure_ascii=False))

    output = PROJECT_ROOT / "results/pien/source_group_cv_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(output)
