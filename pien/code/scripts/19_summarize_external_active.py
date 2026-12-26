#!/usr/bin/env python3
"""Summarize the fixed ten-epoch, five-seed AffectNet active-view extension."""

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
RESULT_DIR = PROJECT_ROOT / "results/pien/external_active"
OUTPUT_PATH = (
    PROJECT_ROOT / "results/pien/external_active_fixed10_summary.json"
)


def load_result(tag: str, split: str) -> dict[str, float]:
    payload = json.loads(
        (RESULT_DIR / f"{tag}_{split}_normal.json").read_text(
            encoding="utf-8"
        )
    )
    result = payload["result"]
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


def load_calibration(tag: str) -> dict[str, object]:
    payload = json.loads(
        (RESULT_DIR / f"{tag}_calibration.json").read_text(encoding="utf-8")
    )
    output = {}
    for budget in ("1", "3", "5"):
        block = payload["budgets"][budget]
        output[f"b{budget}"] = {
            "temperature": float(block["temperature"]["temperature"]),
            "raw_ece": float(block["raw"]["ece"]),
            "temperature_ece": float(block["temperature"]["ece"]),
        }
    return output


def main() -> None:
    methods = {
        "pien": "pien_ext10_v1",
        "transformer_parameter_matched": "tmparam_ext10_v1",
    }
    output: dict[str, object] = {
        "protocol": {
            "train_instances": 3500,
            "validation_instances": 567,
            "test_instances": 2282,
            "classes": 7,
            "views_per_instance": 15,
            "training_seeds": 5,
            "evaluation_seeds": 5,
            "epochs": 10,
            "sadl_weight": 0.0,
        },
        "methods": {},
    }
    for method, prefix in methods.items():
        records = []
        calibration = []
        for seed in range(5):
            tag = f"{prefix}_seed{seed}"
            records.append(
                {
                    "seed": seed,
                    "validation": load_result(tag, "val"),
                    "test": load_result(tag, "test"),
                }
            )
            calibration.append(load_calibration(tag))

        metric_summary = {}
        for split in ("validation", "test"):
            key_name = "validation" if split == "validation" else "test"
            keys = list(records[0][key_name])
            matrix = np.asarray(
                [[row[key_name][key] for key in keys] for row in records],
                dtype=np.float64,
            )
            metric_summary[split] = {
                "mean": {
                    key: float(matrix[:, index].mean())
                    for index, key in enumerate(keys)
                },
                "sample_std": {
                    key: float(matrix[:, index].std(ddof=1))
                    for index, key in enumerate(keys)
                },
            }
        output["methods"][method] = {
            "per_seed": records,
            "summary": metric_summary,
            "calibration": calibration,
        }

    OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["methods"], indent=2)[:1000])


if __name__ == "__main__":
    main()
