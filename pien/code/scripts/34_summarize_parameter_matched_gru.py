#!/usr/bin/env python3
"""Summarize PIEN versus original and parameter-matched GRU checkpoints."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
OUTPUT_PATH = (
    PROJECT_ROOT
    / "results/pien/parameter_matched_gru_summary.json"
)
TAGS = {
    "pien": [
        "pien_aff_v1_seed0",
        "pien_aff_final_seed1",
        "pien_aff_final_seed2",
        "pien_aff_final_seed3",
        "pien_aff_final_seed4",
    ],
    "gru_state192": [f"gru_aff_v1_seed{seed}" for seed in range(5)],
    "gru_state185_matched": [
        f"gru_param185_v1_seed{seed}" for seed in range(5)
    ],
}


def load_metrics(tag: str, split: str) -> dict[str, float]:
    payload = json.loads(
        (EVAL_DIR / f"{tag}_{split}_normal.json").read_text(
            encoding="utf-8"
        )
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
    for key in rows[0]:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        output["mean"][key] = float(values.mean())
        output["sample_std"][key] = float(values.std(ddof=1))
    return output


def main() -> None:
    output: dict[str, object] = {
        "protocol": (
            "five-seed CC-FER comparison; GRU state width 185 gives "
            "814,155 core parameters versus 815,526 for PIEN"
        ),
        "splits": {},
    }
    for split in ("val", "test"):
        split_result: dict[str, object] = {}
        for method, tags in TAGS.items():
            split_result[method] = summarize(tags, split)
        for gru_name in ("gru_state192", "gru_state185_matched"):
            differences = [
                load_metrics(TAGS["pien"][seed], split)["bm_f1"]
                - load_metrics(TAGS[gru_name][seed], split)["bm_f1"]
                for seed in range(5)
            ]
            positives = int(sum(value > 0 for value in differences))
            tail = min(positives, 5 - positives)
            split_result[f"paired_pien_minus_{gru_name}"] = {
                "per_seed": differences,
                "mean": float(np.mean(differences)),
                "sample_std": float(np.std(differences, ddof=1)),
                "positive_seeds": positives,
                "exact_two_sided_sign_permutation_p": (
                    2.0
                    * sum(math.comb(5, k) for k in range(tail + 1))
                    / (2**5)
                ),
            }
        split_result["parameters"] = {
            "pien": 815526,
            "gru_state192": 865318,
            "gru_state185_matched": 814155,
        }
        output["splits"][split] = split_result
    OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
