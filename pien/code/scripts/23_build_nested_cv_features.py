#!/usr/bin/env python3
"""Build nested source-group folds with a training-only inner validation set.

The outer five-fold partition is identical to the original source-group
analysis. Each outer training partition is further divided into an inner
training set and an inner validation set. The outer held-out partition is
written as ``test.npz`` and is never exposed to checkpoint selection.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    path
    for path in (_HERE.parents[2], _HERE.parents[1])
    if (path / "data/manifests/manifest_all.csv").exists() or (path / "data/features/convnext_tiny_imagenet/train.npz").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.training import load_factor_map, load_split_bank


OUTER_SEED = 20261225
INNER_SEED_BASE = 20261226


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_bank(
    path: Path,
    instance_ids: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    index: np.ndarray,
) -> None:
    np.savez_compressed(
        path,
        instance_ids=instance_ids[index].astype("U64"),
        features=features[index],
        labels=labels[index].astype(np.int64),
    )


def main() -> None:
    factor_map = load_factor_map(
        PROJECT_ROOT / "data/manifests/factor_manifest.csv"
    )
    source = PROJECT_ROOT / "data/features/convnext_tiny_affectnet"
    train_bank = load_split_bank(source, "train", factor_map)
    val_bank = load_split_bank(source, "val", factor_map)

    instance_ids = np.concatenate(
        [train_bank["instance_ids"], val_bank["instance_ids"]]
    )
    features = np.concatenate(
        [train_bank["features"], val_bank["features"]], axis=0
    )
    labels = np.concatenate(
        [train_bank["labels"], val_bank["labels"]], axis=0
    ).astype(np.int64)
    if len(set(instance_ids)) != len(instance_ids):
        raise RuntimeError("Source-group overlap inside development pool")
    if features.shape[0] != len(labels) or features.shape[1:3] != (3, 5):
        raise RuntimeError(f"Unexpected feature shape: {features.shape}")

    all_indices = np.arange(len(labels), dtype=np.int64)
    outer_splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=OUTER_SEED,
    )
    manifest: dict[str, object] = {
        "protocol": (
            "nested five-fold source-group CV; outer held-out test is never "
            "used for checkpoint selection"
        ),
        "n_instances": int(len(labels)),
        "n_classes": int(len(np.unique(labels))),
        "outer_seed": OUTER_SEED,
        "inner_seed_base": INNER_SEED_BASE,
        "source_train_npz_sha256": sha256(source / "train.npz"),
        "source_val_npz_sha256": sha256(source / "val.npz"),
        "folds": [],
    }

    for fold, (outer_fit, outer_held) in enumerate(
        outer_splitter.split(
            np.zeros(len(labels)),
            labels,
            groups=instance_ids,
        )
    ):
        fit_ids = set(instance_ids[outer_fit])
        held_ids = set(instance_ids[outer_held])
        if fit_ids & held_ids:
            raise RuntimeError(f"Outer fold {fold} leaks source groups")

        # The original non-nested CV used the same outer splitter and wrote
        # the outer held-out IDs to these files. Verify exact compatibility.
        original_outer = PROJECT_ROOT / (
            f"data/features/ccfer_cv_f{fold}/val.npz"
        )
        original_ids = set(np.load(original_outer)["instance_ids"].tolist())
        if original_ids != held_ids:
            raise RuntimeError(
                f"Outer fold {fold} differs from original source-group CV"
            )

        inner_splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=INNER_SEED_BASE + fold,
        )
        inner_fit_local, inner_val_local = next(
            inner_splitter.split(
                np.zeros(len(outer_fit)),
                labels[outer_fit],
                groups=instance_ids[outer_fit],
            )
        )
        inner_fit = outer_fit[inner_fit_local]
        inner_val = outer_fit[inner_val_local]
        if (
            set(instance_ids[inner_fit]) & set(instance_ids[inner_val])
            or set(instance_ids[inner_fit]) & held_ids
            or set(instance_ids[inner_val]) & held_ids
        ):
            raise RuntimeError(f"Nested fold {fold} leaks source groups")

        destination = PROJECT_ROOT / "data/features" / f"ccfer_nested_f{fold}"
        destination.mkdir(parents=True, exist_ok=True)
        save_bank(
            destination / "train.npz",
            instance_ids,
            features,
            labels,
            inner_fit,
        )
        save_bank(
            destination / "val.npz",
            instance_ids,
            features,
            labels,
            inner_val,
        )
        save_bank(
            destination / "test.npz",
            instance_ids,
            features,
            labels,
            outer_held,
        )

        record = {
            "fold": fold,
            "inner_train_instances": int(len(inner_fit)),
            "inner_validation_instances": int(len(inner_val)),
            "outer_test_instances": int(len(outer_held)),
            "inner_train_class_counts": np.bincount(
                labels[inner_fit], minlength=7
            ).tolist(),
            "inner_validation_class_counts": np.bincount(
                labels[inner_val], minlength=7
            ).tolist(),
            "outer_test_class_counts": np.bincount(
                labels[outer_held], minlength=7
            ).tolist(),
            "inner_train_ids": instance_ids[inner_fit].tolist(),
            "inner_validation_ids": instance_ids[inner_val].tolist(),
            "outer_test_ids": instance_ids[outer_held].tolist(),
        }
        manifest["folds"].append(record)
        print(
            json.dumps(
                {
                    key: value
                    for key, value in record.items()
                    if not key.endswith("_ids")
                }
            ),
            flush=True,
        )

    output = (
        PROJECT_ROOT / "results/pien/nested_source_group_cv_manifest.json"
    )
    output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
