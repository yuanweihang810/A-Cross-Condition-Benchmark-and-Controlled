#!/usr/bin/env python3
"""Summarize five-seed AffectNet stress test for all three temporal cores."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
EXTERNAL_EVAL_DIR = PROJECT_ROOT / "results/pien/external_active"
OUTPUT_PATH = (
    PROJECT_ROOT / "results/pien/external_active_three_method_summary.json"
)
TAGS = {
    "pien": [f"pien_ext10_v1_seed{seed}" for seed in range(5)],
    "tmparam": [f"tmparam_ext10_v1_seed{seed}" for seed in range(5)],
    "tmflop": [f"tmflop_ext10_v1_seed{seed}" for seed in range(5)],
}
METRICS = (
    "bm_f1",
    "macro_f1_at_3",
    "ece_at_3",
    "nll_at_3",
    "brier_at_3",
)


def load_metrics(tag: str, split: str) -> dict[str, float]:
    filename = f"{tag}_{split}_normal.json"
    path = EVAL_DIR / filename
    if not path.exists():
        path = EXTERNAL_EVAL_DIR / filename
    payload = json.loads(
        path.read_text(encoding="utf-8")
    )
    raw = payload["result"]["metrics"]
    f1 = [raw[str(budget)]["macro_f1"] for budget in range(1, 6)]
    return {
        "bm_f1": float(np.mean(f1)),
        "macro_f1_at_3": float(raw["3"]["macro_f1"]),
        "ece_at_3": float(raw["3"]["ece"]),
        "nll_at_3": float(raw["3"]["nll"]),
        "brier_at_3": float(raw["3"]["brier"]),
    }


def summarize(tags: list[str], split: str) -> dict[str, object]:
    rows = [load_metrics(tag, split) for tag in tags]
    output = {"per_seed": rows, "mean": {}, "sample_std": {}}
    for metric in METRICS:
        values = np.asarray([row[metric] for row in rows], dtype=np.float64)
        output["mean"][metric] = float(values.mean())
        output["sample_std"][metric] = float(values.std(ddof=1))
    return output


def main() -> None:
    result: dict[str, object] = {
        "protocol": (
            "same-corpus AffectNet active-view stress test, 10 epochs, "
            "SADL disabled, five training seeds"
        ),
        "methods": {},
        "paired_bm_f1_differences": {},
    }
    metrics_by_split = {"val": {}, "test": {}}
    for split in ("val", "test"):
        result["methods"][split] = {}
        for method, tags in TAGS.items():
            result["methods"][split][method] = summarize(tags, split)
            metrics_by_split[split][method] = np.asarray(
                [load_metrics(tag, split)["bm_f1"] for tag in tags]
            )
    for control in ("tmparam", "tmflop"):
        differences = (
            metrics_by_split["test"][control]
            - metrics_by_split["test"]["pien"]
        )
        positives = int((differences > 0).sum())
        tail = min(positives, 5 - positives)
        result["paired_bm_f1_differences"][f"{control}_minus_pien"] = {
            "per_seed": differences.tolist(),
            "mean": float(differences.mean()),
            "sample_std": float(differences.std(ddof=1)),
            "positive_seeds": positives,
            "exact_two_sided_sign_permutation_p": (
                2.0
                * sum(math.comb(5, k) for k in range(tail + 1))
                / (2**5)
            ),
        }
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
