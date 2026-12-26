#!/usr/bin/env python3
"""Summarize residual/STOP, SADL and world-model component ablations."""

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
OUTPUT_PATH = PROJECT_ROOT / "results/pien/component_ablation_summary.json"


def baseline_files(seed: int, split: str) -> list[str]:
    stem = "pien_aff_v1_seed0" if seed == 0 else f"pien_aff_final_seed{seed}"
    return [f"{stem}_{split}_normal.json"]


def tag_files(prefix: str, seed: int, split: str) -> list[str]:
    return [f"{prefix}_seed{seed}_{split}_normal.json"]


def read_metrics(filename: str) -> dict[str, float]:
    result = json.loads(
        (RESULT_DIR / filename).read_text(encoding="utf-8")
    )["result"]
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


def summarize_configuration(
    file_getter,
) -> dict[str, object]:
    output: dict[str, object] = {}
    for split in ("val", "test"):
        per_seed = []
        for seed in range(5):
            filename = file_getter(seed, split)[0]
            per_seed.append(
                {"seed": seed, **read_metrics(filename)}
            )
        keys = [
            key
            for key in per_seed[0]
            if key != "seed"
        ]
        matrix = np.asarray(
            [[row[key] for key in keys] for row in per_seed],
            dtype=np.float64,
        )
        output[split] = {
            "per_seed": per_seed,
            "mean": {
                key: float(matrix[:, index].mean())
                for index, key in enumerate(keys)
            },
            "sample_std": {
                key: float(matrix[:, index].std(ddof=1))
                for index, key in enumerate(keys)
            },
        }
    return output


def main() -> None:
    configurations = {
        "residual0_stop0_sadl_on": baseline_files,
        "residual1_stop0_sadl_on": lambda seed, split: tag_files(
            "ablate_res1stop0", seed, split
        ),
        "residual0_stop1_sadl_on": lambda seed, split: tag_files(
            "ablate_res0stop1", seed, split
        ),
        "residual1_stop1_sadl_on": lambda seed, split: tag_files(
            "pien_aff_v4", seed, split
        ),
        "residual0_stop0_sadl_off": lambda seed, split: tag_files(
            "ablate_sadloff", seed, split
        ),
        "residual0_stop0_deterministic_world": lambda seed, split: tag_files(
            "ablate_detworld", seed, split
        ),
    }
    output = {
        "protocol": (
            "five training seeds; residual/STOP 2x2 with SADL enabled, "
            "plus SADL-off and deterministic-world contrasts at residual0/stop0"
        ),
        "configurations": {
            name: summarize_configuration(getter)
            for name, getter in configurations.items()
        },
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["configurations"], indent=2)[:1200])


if __name__ == "__main__":
    main()
