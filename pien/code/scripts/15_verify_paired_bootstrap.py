#!/usr/bin/env python3
"""Verify five-seed ensemble differences with paired class-stratified bootstrap."""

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
PREDICTION_DIR = PROJECT_ROOT / "results/pien/evaluations"
OUTPUT_PATH = PROJECT_ROOT / "results/pien/paired_bootstrap_v1_verified.json"


def load_predictions(filename: str) -> dict[str, np.ndarray]:
    with np.load(PREDICTION_DIR / filename, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def average_seed_predictions(
    filenames: list[str],
) -> dict[str, np.ndarray]:
    predictions = [load_predictions(name) for name in filenames]
    keys = predictions[0].keys()
    return {
        key: np.mean([item[key] for item in predictions], axis=0)
        for key in keys
    }


def macro_f1_matrix(
    labels: np.ndarray, predictions: np.ndarray, classes: int = 7
) -> np.ndarray:
    """Compute macro-F1 for each bootstrap row without sklearn overhead."""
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
        (bootstrap_count, instance_count, classes), dtype=np.uint8
    )
    predicted = np.zeros_like(onehot)
    onehot[rows, columns, labels] = 1
    predicted[rows, columns, predictions] = 1
    true_positive = (onehot & predicted).sum(axis=1)
    false_positive = ((1 - onehot) & predicted).sum(axis=1)
    false_negative = (onehot & (1 - predicted)).sum(axis=1)
    denominator = 2 * true_positive + false_positive + false_negative
    return (2 * true_positive / np.maximum(denominator, 1e-12)).mean(
        axis=1
    )


def ensemble_metrics(prediction: dict[str, np.ndarray]) -> dict[str, float]:
    labels = prediction["labels"].astype(np.int64)
    metrics = {}
    values = []
    for budget in range(1, 6):
        prediction_labels = np.argmax(
            prediction[f"probabilities_b{budget}"], axis=1
        )
        f1 = macro_f1_matrix(
            labels[None, :],
            prediction_labels[None, :],
        )
        metrics[f"macro_f1_at_{budget}"] = float(f1[0])
        values.append(float(f1[0]))
    metrics["au_fer"] = float(np.mean(values))
    return metrics


def main() -> None:
    rng = np.random.default_rng(20261225)
    bootstrap_count = 10_000
    result: dict[str, object] = {
        "protocol": (
            "five-seed probability averaging followed by paired, "
            "class-stratified instance bootstrap"
        ),
        "bootstrap_samples": bootstrap_count,
        "seed": 20261225,
        "splits": {},
    }

    for split in ("val", "test"):
        pien_files = [
            f"pien_aff_v1_seed0_{split}_normal_predictions.npz"
        ] + [
            f"pien_aff_final_seed{seed}_{split}_normal_predictions.npz"
            for seed in range(1, 5)
        ]
        pien = average_seed_predictions(pien_files)
        labels = pien["labels"].astype(np.int64)
        instance_count = len(labels)
        groups = [
            np.flatnonzero(labels == class_id)
            for class_id in range(7)
        ]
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

        pien_budget_f1 = np.stack(
            [
                macro_f1_matrix(
                    bootstrap_labels,
                    np.argmax(
                        pien[f"probabilities_b{budget}"][indices], axis=2
                    ),
                )
                for budget in range(1, 6)
            ],
            axis=1,
        )
        pien_au = pien_budget_f1.mean(axis=1)
        split_result: dict[str, object] = {
            "pien_ensemble": ensemble_metrics(pien),
            "comparisons": {},
        }

        for control in ("tmv1_param", "tmv1_flop"):
            control_files = [
                f"{control}_seed{seed}_{split}_normal_predictions.npz"
                for seed in range(5)
            ]
            baseline = average_seed_predictions(control_files)
            baseline_budget_f1 = np.stack(
                [
                    macro_f1_matrix(
                        bootstrap_labels,
                        np.argmax(
                            baseline[f"probabilities_b{budget}"][indices],
                            axis=2,
                        ),
                    )
                    for budget in range(1, 6)
                ],
                axis=1,
            )
            baseline_au = baseline_budget_f1.mean(axis=1)
            au_difference = pien_au - baseline_au
            b3_difference = (
                pien_budget_f1[:, 2] - baseline_budget_f1[:, 2]
            )
            pien_metrics = ensemble_metrics(pien)
            baseline_metrics = ensemble_metrics(baseline)
            split_result["comparisons"][control] = {
                "au_fer": {
                    "difference": float(
                        pien_metrics["au_fer"]
                        - baseline_metrics["au_fer"]
                    ),
                    "ci95": np.quantile(
                        au_difference, [0.025, 0.975]
                    ).tolist(),
                    "bootstrap_mean_difference": float(
                        au_difference.mean()
                    ),
                },
                "macro_f1_at_3": {
                    "difference": float(
                        pien_metrics["macro_f1_at_3"]
                        - baseline_metrics["macro_f1_at_3"]
                    ),
                    "ci95": np.quantile(
                        b3_difference, [0.025, 0.975]
                    ).tolist(),
                    "bootstrap_mean_difference": float(
                        b3_difference.mean()
                    ),
                },
            }
        result["splits"][split] = split_result

    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
