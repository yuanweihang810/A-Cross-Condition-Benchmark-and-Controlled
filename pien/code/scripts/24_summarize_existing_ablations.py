#!/usr/bin/env python3
"""Summarize validation/test evidence for existing five-seed ablations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
OUTPUT_PATH = (
    PROJECT_ROOT / "results/pien/supplementary_ablation_summary.json"
)

PRIMARY_TAGS = {
    0: "pien_aff_v1_seed0",
    1: "pien_aff_final_seed1",
    2: "pien_aff_final_seed2",
    3: "pien_aff_final_seed3",
    4: "pien_aff_final_seed4",
}

TEMPORAL_FAMILIES = {
    "gru": "gru_aff_v1",
    "causal_convolution": "causalconv_aff_v1",
}

EVIDENCE_FAMILIES = {
    "dirichlet_reference": "pien_ref20",
    "no_evidence_reweighting": "nonovelty_aff_v1",
    "probability_averaging": "probaverage_aff_v1",
    "log_probability_pooling": "logpool_aff_v1",
}


def load_metrics(tag: str, split: str) -> dict[str, float]:
    path = EVAL_DIR / f"{tag}_{split}_normal.json"
    result = json.loads(path.read_text(encoding="utf-8"))["result"]
    metrics = result["metrics"]
    budget_f1 = [metrics[str(budget)]["macro_f1"] for budget in range(1, 6)]
    return {
        "bm_f1": float(np.mean(budget_f1)),
        "macro_f1_at_3": float(metrics["3"]["macro_f1"]),
        "ece_at_3": float(metrics["3"]["ece"]),
        "nll_at_3": float(metrics["3"]["nll"]),
        "brier_at_3": float(metrics["3"]["brier"]),
    }


def load_predictions(filename: str) -> dict[str, np.ndarray]:
    with np.load(EVAL_DIR / filename, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def average_seed_predictions(tags: list[str], split: str) -> dict[str, np.ndarray]:
    items = [
        load_predictions(f"{tag}_{split}_normal_predictions.npz")
        for tag in tags
    ]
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
    true_positive = (onehot & predicted).sum(axis=1)
    false_positive = ((1 - onehot) & predicted).sum(axis=1)
    false_negative = (onehot & (1 - predicted)).sum(axis=1)
    denominator = 2 * true_positive + false_positive + false_negative
    return (2 * true_positive / np.maximum(denominator, 1e-12)).mean(axis=1)


def ensemble_metrics(prediction: dict[str, np.ndarray]) -> dict[str, float]:
    labels = prediction["labels"].astype(np.int64)
    values = []
    for budget in range(1, 6):
        predicted = np.argmax(
            prediction[f"probabilities_b{budget}"],
            axis=1,
        )
        values.append(
            float(macro_f1_matrix(labels[None, :], predicted[None, :])[0])
        )
    return {
        "macro_f1_at_1": values[0],
        "macro_f1_at_3": values[2],
        "macro_f1_at_5": values[4],
        "bm_f1": float(np.mean(values)),
    }


def bootstrap_comparison(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    indices: np.ndarray,
    bootstrap_labels: np.ndarray,
) -> dict[str, object]:
    reference_budget = np.stack(
        [
            macro_f1_matrix(
                bootstrap_labels,
                np.argmax(
                    reference[f"probabilities_b{budget}"][indices],
                    axis=2,
                ),
            )
            for budget in range(1, 6)
        ],
        axis=1,
    )
    candidate_budget = np.stack(
        [
            macro_f1_matrix(
                bootstrap_labels,
                np.argmax(
                    candidate[f"probabilities_b{budget}"][indices],
                    axis=2,
                ),
            )
            for budget in range(1, 6)
        ],
        axis=1,
    )
    reference_bm = reference_budget.mean(axis=1)
    candidate_bm = candidate_budget.mean(axis=1)
    bm_difference = candidate_bm - reference_bm
    b3_difference = candidate_budget[:, 2] - reference_budget[:, 2]
    reference_metrics = ensemble_metrics(reference)
    candidate_metrics = ensemble_metrics(candidate)
    return {
        "reference": reference_metrics,
        "candidate": candidate_metrics,
        "bm_f1": {
            "difference": (
                candidate_metrics["bm_f1"] - reference_metrics["bm_f1"]
            ),
            "ci95": np.quantile(bm_difference, [0.025, 0.975]).tolist(),
        },
        "macro_f1_at_3": {
            "difference": (
                candidate_metrics["macro_f1_at_3"]
                - reference_metrics["macro_f1_at_3"]
            ),
            "ci95": np.quantile(b3_difference, [0.025, 0.975]).tolist(),
        },
    }


def summarize_tags(tags: list[str], split: str) -> dict[str, object]:
    rows = [load_metrics(tag, split) for tag in tags]
    keys = list(rows[0])
    matrix = np.asarray(
        [[row[key] for key in keys] for row in rows],
        dtype=np.float64,
    )
    return {
        "keys": keys,
        "per_seed": rows,
        "mean": {
            key: float(matrix[:, index].mean())
            for index, key in enumerate(keys)
        },
        "sample_std": {
            key: float(matrix[:, index].std(ddof=1))
            for index, key in enumerate(keys)
        },
    }


def main() -> None:
    rng = np.random.default_rng(20261226)
    bootstrap_count = 10_000
    result: dict[str, object] = {
        "protocol": (
            "five-seed validation/test ablation analysis; BM-F1 is the "
            "arithmetic mean of macro-F1 across budgets 1-5"
        ),
        "bootstrap_samples": bootstrap_count,
        "bootstrap_seed": 20261226,
        "splits": {},
    }

    for split in ("val", "test"):
        primary_tags = [PRIMARY_TAGS[seed] for seed in range(5)]
        reference20_tags = [
            f"{EVIDENCE_FAMILIES['dirichlet_reference']}_seed{seed}"
            for seed in range(5)
        ]
        primary_prediction = average_seed_predictions(primary_tags, split)
        reference20_prediction = average_seed_predictions(
            reference20_tags,
            split,
        )
        labels = primary_prediction["labels"].astype(np.int64)
        groups = [
            np.flatnonzero(labels == class_id) for class_id in range(7)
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

        split_result: dict[str, object] = {
            "primary_pien": summarize_tags(primary_tags, split),
            "temporal_core": {},
            "evidence_update": {},
        }
        for family, prefix in TEMPORAL_FAMILIES.items():
            tags = [f"{prefix}_seed{seed}" for seed in range(5)]
            candidate_prediction = average_seed_predictions(tags, split)
            paired = np.asarray(
                [
                    load_metrics(tags[seed], split)["bm_f1"]
                    - load_metrics(primary_tags[seed], split)["bm_f1"]
                    for seed in range(5)
                ]
            )
            split_result["temporal_core"][family] = {
                "summary": summarize_tags(tags, split),
                "paired_seed_bm_f1_difference": paired.tolist(),
                "paired_seed_mean_difference": float(paired.mean()),
                "paired_seed_sample_std": float(paired.std(ddof=1)),
                "positive_seeds": int((paired > 0).sum()),
                "ensemble_bootstrap_vs_primary_pien": bootstrap_comparison(
                    primary_prediction,
                    candidate_prediction,
                    indices,
                    bootstrap_labels,
                ),
            }
        for family, prefix in EVIDENCE_FAMILIES.items():
            if family == "dirichlet_reference":
                tags = reference20_tags
                candidate_prediction = reference20_prediction
                comparison = bootstrap_comparison(
                    primary_prediction,
                    candidate_prediction,
                    indices,
                    bootstrap_labels,
                )
                entry = {
                    "summary": summarize_tags(tags, split),
                    "comparison_reference": "primary_pien",
                    "ensemble_bootstrap": comparison,
                }
            else:
                tags = [f"{prefix}_seed{seed}" for seed in range(5)]
                candidate_prediction = average_seed_predictions(tags, split)
                paired = np.asarray(
                    [
                        load_metrics(reference20_tags[seed], split)["bm_f1"]
                        - load_metrics(tags[seed], split)["bm_f1"]
                        for seed in range(5)
                    ]
                )
                entry = {
                    "summary": summarize_tags(tags, split),
                    "paired_seed_reference_minus_variant": paired.tolist(),
                    "paired_seed_mean_difference": float(paired.mean()),
                    "paired_seed_sample_std": float(paired.std(ddof=1)),
                    "positive_seeds": int((paired > 0).sum()),
                    "ensemble_bootstrap_vs_reference": bootstrap_comparison(
                        reference20_prediction,
                        candidate_prediction,
                        indices,
                        bootstrap_labels,
                    ),
                }
            split_result["evidence_update"][family] = entry
        result["splits"][split] = split_result

    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
