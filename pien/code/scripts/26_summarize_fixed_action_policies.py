#!/usr/bin/env python3
"""Summarize model, cyclic, and random fixed action-policy evaluations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
OUTPUT_PATH = (
    PROJECT_ROOT / "results/pien/fixed_action_policy_summary.json"
)

TAGS = {
    "pien": [
        "pien_aff_v1_seed0",
        "pien_aff_final_seed1",
        "pien_aff_final_seed2",
        "pien_aff_final_seed3",
        "pien_aff_final_seed4",
    ],
    "tm_param": [f"tmv1_param_seed{seed}" for seed in range(5)],
    "tm_flop": [f"tmv1_flop_seed{seed}" for seed in range(5)],
}
POLICIES = ("model", "cyclic", "random_fixed")


def filename(tag: str, split: str, policy: str, predictions: bool = False) -> str:
    suffix = "normal" if policy == "model" else f"normal_{policy}"
    extension = "_predictions.npz" if predictions else ".json"
    return f"{tag}_{split}_{suffix}{extension}"


def load_metrics(tag: str, split: str, policy: str) -> dict[str, float]:
    payload = json.loads(
        (EVAL_DIR / filename(tag, split, policy)).read_text(encoding="utf-8")
    )
    metrics = payload["result"]["metrics"]
    f1 = [metrics[str(budget)]["macro_f1"] for budget in range(1, 6)]
    return {
        "bm_f1": float(np.mean(f1)),
        "macro_f1_at_3": float(metrics["3"]["macro_f1"]),
        "ece_at_3": float(metrics["3"]["ece"]),
        "nll_at_3": float(metrics["3"]["nll"]),
        "brier_at_3": float(metrics["3"]["brier"]),
        "actions": payload["result"].get("action_counts", {}),
    }


def summary(tags: list[str], split: str, policy: str) -> dict[str, object]:
    rows = [load_metrics(tag, split, policy) for tag in tags]
    numeric_keys = [
        "bm_f1",
        "macro_f1_at_3",
        "ece_at_3",
        "nll_at_3",
        "brier_at_3",
    ]
    output = {"per_seed": rows, "mean": {}, "sample_std": {}}
    for key in numeric_keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        output["mean"][key] = float(values.mean())
        output["sample_std"][key] = float(values.std(ddof=1))
    return output


def main() -> None:
    output: dict[str, object] = {
        "protocol": (
            "matched-budget active-view evaluation under model-selected, "
            "cyclic-fixed, and random-fixed action policies"
        ),
        "policies": list(POLICIES),
        "splits": {},
    }
    for split in ("val", "test"):
        split_result: dict[str, object] = {}
        for policy in POLICIES:
            policy_result: dict[str, object] = {}
            for family, tags in TAGS.items():
                policy_result[family] = summary(tags, split, policy)
            paired: dict[str, object] = {}
            for family in ("tm_param", "tm_flop"):
                differences = [
                    load_metrics(TAGS["pien"][seed], split, policy)["bm_f1"]
                    - load_metrics(TAGS[family][seed], split, policy)["bm_f1"]
                    for seed in range(5)
                ]
                paired[family] = {
                    "per_seed_pien_minus_control": differences,
                    "mean": float(np.mean(differences)),
                    "sample_std": float(np.std(differences, ddof=1)),
                    "positive_seeds": int(
                        sum(value > 0 for value in differences)
                    ),
                }
            policy_result["paired_bm_f1"] = paired
            split_result[policy] = policy_result

        # Quantify how much each model changes when its policy is replaced.
        policy_shifts: dict[str, object] = {}
        for family, tags in TAGS.items():
            family_shift = {}
            for policy in ("cyclic", "random_fixed"):
                differences = [
                    load_metrics(tag, split, policy)["bm_f1"]
                    - load_metrics(tag, split, "model")["bm_f1"]
                    for tag in tags
                ]
                family_shift[policy] = {
                    "per_seed_fixed_minus_model": differences,
                    "mean": float(np.mean(differences)),
                    "sample_std": float(np.std(differences, ddof=1)),
                }
            policy_shifts[family] = family_shift
        split_result["fixed_minus_model_policy"] = policy_shifts
        output["splits"][split] = split_result

    OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
