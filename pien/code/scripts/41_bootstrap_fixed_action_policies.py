#!/usr/bin/env python3
"""Paired bootstrap for fixed-action-policy comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
OUTPUT = (
    PROJECT_ROOT
    / "results/pien/fixed_action_policy_bootstrap.json"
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


def load_average(
    tags: list[str], split: str, policy: str
) -> dict[str, np.ndarray]:
    suffix = "normal" if policy == "model" else f"normal_{policy}"
    items = []
    for tag in tags:
        with np.load(
            EVAL_DIR / f"{tag}_{split}_{suffix}_predictions.npz",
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
    rows_count, instances = labels.shape
    rows = np.broadcast_to(
        np.arange(rows_count)[:, None], (rows_count, instances)
    )
    columns = np.broadcast_to(
        np.arange(instances)[None, :], (rows_count, instances)
    )
    onehot = np.zeros((rows_count, instances, classes), dtype=np.uint8)
    predicted = np.zeros_like(onehot)
    onehot[rows, columns, labels] = 1
    predicted[rows, columns, predictions] = 1
    tp = (onehot & predicted).sum(axis=1)
    fp = ((1 - onehot) & predicted).sum(axis=1)
    fn = (onehot & (1 - predicted)).sum(axis=1)
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)).mean(axis=1)


def budget_bootstrap(prediction, indices, labels):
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
        output["splits"][split] = {}
        for policy in ("model", "cyclic", "random_fixed"):
            reference = load_average(TAGS["pien"], split, policy)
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
            policy_result = {}
            for control in ("tm_param", "tm_flop"):
                control_pred = load_average(
                    TAGS[control], split, policy
                )
                control_budget = budget_bootstrap(
                    control_pred, indices, bootstrap_labels
                )
                control_bm = control_budget.mean(axis=1)
                delta_bm = reference_bm - control_bm
                delta_b3 = reference_budget[:, 2] - control_budget[:, 2]
                policy_result[control] = {
                    "bm_f1_difference": float(delta_bm.mean()),
                    "bm_f1_ci95": np.quantile(
                        delta_bm, [0.025, 0.975]
                    ).tolist(),
                    "b3_difference": float(delta_b3.mean()),
                    "b3_ci95": np.quantile(
                        delta_b3, [0.025, 0.975]
                    ).tolist(),
                }
            output["splits"][split][policy] = policy_result
    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
