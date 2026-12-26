#!/usr/bin/env python3
"""Three-seed nested source-group CV summary."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
OUTPUT = (
    PROJECT_ROOT
    / "results/pien/nested_source_group_cv_3seed_summary.json"
)
METHODS = ("pien", "tmparam", "tmflop")
SEEDS = range(3)


def macro_f1_matrix(labels, predictions, classes=7):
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


def load_prediction(fold: int, method: str, seed: int):
    tag = f"nested_{method}_f{fold}_s{seed}"
    with np.load(
        EVAL_DIR / f"{tag}_test_normal_predictions.npz",
        allow_pickle=False,
    ) as archive:
        return {key: archive[key].copy() for key in archive.files}


def metrics_from_prediction(prediction):
    labels = prediction["labels"].astype(np.int64)
    values = []
    result = {}
    for budget in range(1, 6):
        value = float(
            macro_f1_matrix(
                labels[None, :],
                np.argmax(
                    prediction[f"probabilities_b{budget}"],
                    axis=1,
                )[None, :],
            )[0]
        )
        values.append(value)
        result[f"macro_f1_at_{budget}"] = value
    result["bm_f1"] = float(np.mean(values))
    return result


def concatenate_folds(predictions):
    return {
        key: np.concatenate([item[key] for item in predictions], axis=0)
        for key in predictions[0]
    }


def average_predictions(predictions):
    return {
        key: np.mean([item[key] for item in predictions], axis=0)
        for key in predictions[0]
    }


def exact_sign_p(positives: int, n: int) -> float:
    tail = min(positives, n - positives)
    return float(2.0 * sum(math.comb(n, k) for k in range(tail + 1)) / 2**n)


def main() -> None:
    loaded = {
        method: {
            seed: [load_prediction(fold, method, seed) for fold in range(5)]
            for seed in SEEDS
        }
        for method in METHODS
    }
    output: dict[str, object] = {
        "protocol": (
            "five outer source-group folds x five training seeds; inner "
            "source-group validation selects best epoch; outer held-out split "
            "evaluated once"
        ),
        "fold_metrics_by_seed": {},
        "fold_summary": {},
        "paired_seed_fold_differences": {},
        "pooled_out_of_fold": {},
    }

    for method in METHODS:
        output["fold_metrics_by_seed"][method] = {}
        values = []
        b3_values = []
        per_fold_bm = [[] for _ in range(5)]
        per_fold_b3 = [[] for _ in range(5)]
        for seed in SEEDS:
            rows = []
            for fold in range(5):
                metrics = metrics_from_prediction(
                    loaded[method][seed][fold]
                )
                rows.append(metrics)
                values.append(metrics["bm_f1"])
                b3_values.append(metrics["macro_f1_at_3"])
                per_fold_bm[fold].append(metrics["bm_f1"])
                per_fold_b3[fold].append(metrics["macro_f1_at_3"])
            output["fold_metrics_by_seed"][method][f"seed_{seed}"] = rows
        array = np.asarray(values, dtype=np.float64)
        b3_array = np.asarray(b3_values, dtype=np.float64)
        output["fold_summary"][method] = {
            "n_seed_fold_estimates": len(SEEDS) * 5,
            "mean_bm_f1": float(array.mean()),
            "sample_std_bm_f1": float(array.std(ddof=1)),
            "mean_b3": float(b3_array.mean()),
            "sample_std_b3": float(b3_array.std(ddof=1)),
            "per_fold_mean_bm_f1": [
                float(np.mean(values_fold)) for values_fold in per_fold_bm
            ],
            "per_fold_std_bm_f1": [
                float(np.std(values_fold, ddof=1))
                for values_fold in per_fold_bm
            ],
            "per_fold_mean_b3": [
                float(np.mean(values_fold)) for values_fold in per_fold_b3
            ],
            "per_fold_std_b3": [
                float(np.std(values_fold, ddof=1))
                for values_fold in per_fold_b3
            ],
        }

    for control in ("tmparam", "tmflop"):
        differences = []
        for seed in SEEDS:
            for fold in range(5):
                pien_metric = metrics_from_prediction(
                    loaded["pien"][seed][fold]
                )["bm_f1"]
                control_metric = metrics_from_prediction(
                    loaded[control][seed][fold]
                )["bm_f1"]
                differences.append(pien_metric - control_metric)
        array = np.asarray(differences, dtype=np.float64)
        positives = int((array > 0).sum())
        output["paired_seed_fold_differences"][control] = {
            "per_seed_fold_pien_minus_control": array.tolist(),
            "mean": float(array.mean()),
            "sample_std": float(array.std(ddof=1)),
            "positive_pairs": positives,
            "total_pairs": len(SEEDS) * 5,
            "exact_two_sided_sign_permutation_p": exact_sign_p(
                positives, len(SEEDS) * 5
            ),
        }

    # Five-seed probability ensemble on each fold, then pooled out-of-fold.
    ensemble_by_method = {}
    for method in METHODS:
        fold_ensembles = []
        fold_metrics = []
        for fold in range(5):
            ensemble = average_predictions(
                [loaded[method][seed][fold] for seed in SEEDS]
            )
            fold_ensembles.append(ensemble)
            fold_metrics.append(metrics_from_prediction(ensemble))
        ensemble_by_method[method] = concatenate_folds(fold_ensembles)
        output["pooled_out_of_fold"][f"{method}_fold_ensemble_metrics"] = (
            fold_metrics
        )

    labels = ensemble_by_method["pien"]["labels"].astype(np.int64)
    rng = np.random.default_rng(20261226)
    bootstrap_count = 10_000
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

    def bootstrap_budget(prediction):
        return np.stack(
            [
                macro_f1_matrix(
                    bootstrap_labels,
                    np.argmax(
                        prediction[f"probabilities_b{budget}"][indices],
                        axis=2,
                    ),
                )
                for budget in range(1, 6)
            ],
            axis=1,
        )

    reference_budget = bootstrap_budget(ensemble_by_method["pien"])
    reference_bm = reference_budget.mean(axis=1)
    output["pooled_out_of_fold"]["pien_ensemble"] = (
        metrics_from_prediction(ensemble_by_method["pien"])
    )
    output["pooled_out_of_fold"]["pien_ensemble"]["bootstrap_ci95"] = (
        np.quantile(reference_bm, [0.025, 0.975]).tolist()
    )
    output["pooled_out_of_fold"]["instances"] = int(len(labels))
    for control in ("tmparam", "tmflop"):
        candidate_metrics = metrics_from_prediction(
            ensemble_by_method[control]
        )
        candidate_budget = bootstrap_budget(ensemble_by_method[control])
        candidate_bm = candidate_budget.mean(axis=1)
        difference = reference_bm - candidate_bm
        b3_difference = reference_budget[:, 2] - candidate_budget[:, 2]
        output["pooled_out_of_fold"][f"{control}_ensemble"] = (
            candidate_metrics
        )
        output["pooled_out_of_fold"][f"pien_minus_{control}"] = {
            "bm_f1_difference": (
                output["pooled_out_of_fold"]["pien_ensemble"]["bm_f1"]
                - candidate_metrics["bm_f1"]
            ),
            "bm_f1_ci95": np.quantile(
                difference, [0.025, 0.975]
            ).tolist(),
            "b3_difference": (
                output["pooled_out_of_fold"]["pien_ensemble"][
                    "macro_f1_at_3"
                ]
                - candidate_metrics["macro_f1_at_3"]
            ),
            "b3_ci95": np.quantile(
                b3_difference, [0.025, 0.975]
            ).tolist(),
        }

    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
