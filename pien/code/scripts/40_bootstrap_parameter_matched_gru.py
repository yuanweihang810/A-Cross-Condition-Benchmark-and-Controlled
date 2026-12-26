#!/usr/bin/env python3
"""Paired class-stratified bootstrap for PIEN versus GRU variants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
OUTPUT = (
    PROJECT_ROOT / "results/pien/parameter_matched_gru_bootstrap.json"
)
PIE_TAGS = [
    "pien_aff_v1_seed0",
    "pien_aff_final_seed1",
    "pien_aff_final_seed2",
    "pien_aff_final_seed3",
    "pien_aff_final_seed4",
]
CONTROLS = {
    "gru_state192": [f"gru_aff_v1_seed{seed}" for seed in range(5)],
    "gru_state185_matched": [
        f"gru_param185_v1_seed{seed}" for seed in range(5)
    ],
}


def load_average(tags: list[str], split: str) -> dict[str, np.ndarray]:
    items = []
    for tag in tags:
        with np.load(
            EVAL_DIR / f"{tag}_{split}_normal_predictions.npz",
            allow_pickle=False,
        ) as archive:
            items.append({key: archive[key].copy() for key in archive.files})
    return {
        key: np.mean([item[key] for item in items], axis=0)
        for key in items[0]
    }


def macro_f1_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    classes: int = 7,
) -> np.ndarray:
    bootstrap_count, instance_count = labels.shape
    rows = np.broadcast_to(
        np.arange(bootstrap_count)[:, None],
        (bootstrap_count, instance_count),
    )
    columns = np.broadcast_to(
        np.arange(instance_count)[None, :],
        (bootstrap_count, instance_count),
    )
    onehot = np.zeros(
        (bootstrap_count, instance_count, classes),
        dtype=np.uint8,
    )
    predicted = np.zeros_like(onehot)
    onehot[rows, columns, labels] = 1
    predicted[rows, columns, predictions] = 1
    tp = (onehot & predicted).sum(axis=1)
    fp = ((1 - onehot) & predicted).sum(axis=1)
    fn = (onehot & (1 - predicted)).sum(axis=1)
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)).mean(axis=1)


def budget_bootstrap(
    prediction: dict[str, np.ndarray],
    indices: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    return np.stack(
        [
            macro_f1_matrix(
                labels,
                np.argmax(
                    prediction[f"probabilities_b{budget}"][indices],
                    axis=2,
                ),
            )
            for budget in range(1, 6)
        ],
        axis=1,
    )


def main() -> None:
    rng = np.random.default_rng(20261226)
    bootstrap_count = 10_000
    output: dict[str, object] = {
        "bootstrap_samples": bootstrap_count,
        "bootstrap_seed": 20261226,
        "splits": {},
    }
    for split in ("val", "test"):
        reference = load_average(PIE_TAGS, split)
        labels = reference["labels"].astype(np.int64)
        groups = [np.flatnonzero(labels == cls) for cls in range(7)]
        indices = np.concatenate(
            [
                rng.choice(
                    group,
                    size=(bootstrap_count, len(group)),
                    replace=True,
                )
                for group in groups
            ],
            axis=1,
        )
        bootstrap_labels = labels[indices]
        reference_budget = budget_bootstrap(
            reference, indices, bootstrap_labels
        )
        reference_bm = reference_budget.mean(axis=1)
        split_result = {}
        for name, tags in CONTROLS.items():
            control = load_average(tags, split)
            control_budget = budget_bootstrap(
                control, indices, bootstrap_labels
            )
            control_bm = control_budget.mean(axis=1)
            delta_bm = reference_bm - control_bm
            delta_b3 = reference_budget[:, 2] - control_budget[:, 2]
            split_result[name] = {
                "bm_f1_difference": float(delta_bm.mean()),
                "bm_f1_ci95": np.quantile(
                    delta_bm, [0.025, 0.975]
                ).tolist(),
                "b3_difference": float(delta_b3.mean()),
                "b3_ci95": np.quantile(
                    delta_b3, [0.025, 0.975]
                ).tolist(),
            }
        output["splits"][split] = split_result
    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
