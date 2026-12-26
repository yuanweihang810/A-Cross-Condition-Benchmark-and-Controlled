#!/usr/bin/env python3
"""Summarize the five-fold source-group cross-validation results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


_HERE = Path(__file__).resolve()
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists() or (p / "data/features/convnext_tiny_imagenet/train.npz").exists()
)
RESULT_DIR = PROJECT_ROOT / "results/pien/evaluations"
OUTPUT_PATH = PROJECT_ROOT / "results/pien/source_group_cv_summary.json"


def load_fold(short_name: str, fold: int) -> dict[str, float]:
    path = (
        RESULT_DIR
        / f"cv5s_{short_name}_f{fold}_s0_val_normal.json"
    )
    result = json.loads(path.read_text(encoding="utf-8"))["result"]
    budget_f1 = [
        result["metrics"][str(budget)]["macro_f1"]
        for budget in range(1, 6)
    ]
    b3 = result["metrics"]["3"]
    return {
        "au_fer": float(np.mean(budget_f1)),
        "macro_f1_at_3": float(b3["macro_f1"]),
        "ece_at_3": float(b3["ece"]),
        "nll_at_3": float(b3["nll"]),
        "brier_at_3": float(b3["brier"]),
    }


def main() -> None:
    methods = {
        "pien": "pien",
        "transformer_parameter_matched": "tmparam",
        "transformer_flop_matched": "tmflop",
    }
    output: dict[str, object] = {
        "protocol": (
            "five-fold stratified source-group CV on the 1,093-instance "
            "CC-FER development pool; fixed 190-instance test excluded"
        ),
        "training_seed": 0,
        "training_epochs": 30,
        "sadl_weight": 0.01,
        "methods": {},
        "paired_differences": {},
    }
    raw: dict[str, np.ndarray] = {}
    for method, short_name in methods.items():
        rows = [load_fold(short_name, fold) for fold in range(5)]
        keys = list(rows[0])
        matrix = np.asarray(
            [[row[key] for key in keys] for row in rows],
            dtype=np.float64,
        )
        raw[method] = matrix
        output["methods"][method] = {
            "keys": keys,
            "per_fold": rows,
            "mean": {
                key: float(matrix[:, index].mean())
                for index, key in enumerate(keys)
            },
            "sample_std": {
                key: float(matrix[:, index].std(ddof=1))
                for index, key in enumerate(keys)
            },
        }

    for control in (
        "transformer_parameter_matched",
        "transformer_flop_matched",
    ):
        difference = raw["pien"][:, :2] - raw[control][:, :2]
        output["paired_differences"][control] = {
            "per_fold_au_fer": difference[:, 0].tolist(),
            "per_fold_macro_f1_at_3": difference[:, 1].tolist(),
            "mean_au_fer": float(difference[:, 0].mean()),
            "mean_macro_f1_at_3": float(difference[:, 1].mean()),
            "positive_au_fer_folds": int((difference[:, 0] > 0).sum()),
            "positive_macro_f1_at_3_folds": int(
                (difference[:, 1] > 0).sum()
            ),
        }

    OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
