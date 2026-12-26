#!/usr/bin/env python3
"""Summarize nested source-group CV and pooled out-of-fold predictions."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
OUTPUT_PATH = PROJECT_ROOT / "results/pien/nested_source_group_cv_summary.json"
METHODS = ("pien", "tmparam", "tmflop")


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


def load_prediction(fold: int, method: str) -> dict[str, np.ndarray]:
    tag = f"nested_{method}_f{fold}_s0"
    with np.load(
        EVAL_DIR / f"{tag}_test_normal_predictions.npz",
        allow_pickle=False,
    ) as archive:
        return {key: archive[key].copy() for key in archive.files}


def metrics_from_prediction(
    prediction: dict[str, np.ndarray]
) -> dict[str, float]:
    labels = prediction["labels"].astype(np.int64)
    f1 = []
    metrics = {}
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
        f1.append(value)
        metrics[f"macro_f1_at_{budget}"] = value
    metrics["bm_f1"] = float(np.mean(f1))
    return metrics


def main() -> None:
    manifest = json.loads(
        (
            PROJECT_ROOT
            / "results/pien/nested_source_group_cv_manifest.json"
        ).read_text(encoding="utf-8")
    )
    output: dict[str, object] = {
        "protocol": (
            "outer five-fold source-group test sets evaluated once; best "
            "epoch selected only on an inner source-group validation split"
        ),
        "outer_seed": manifest["outer_seed"],
        "inner_seed_base": manifest["inner_seed_base"],
        "fold_metrics": {},
        "fold_summary": {},
        "paired_fold_differences": {},
        "pooled_out_of_fold": {},
    }
    predictions: dict[str, list[dict[str, np.ndarray]]] = {
        method: [] for method in METHODS
    }
    for fold in range(5):
        output["fold_metrics"][f"fold_{fold}"] = {}
        for method in METHODS:
            prediction = load_prediction(fold, method)
            predictions[method].append(prediction)
            output["fold_metrics"][f"fold_{fold}"][method] = (
                metrics_from_prediction(prediction)
            )

    for method in METHODS:
        values = np.asarray(
            [
                output["fold_metrics"][f"fold_{fold}"][method]["bm_f1"]
                for fold in range(5)
            ],
            dtype=np.float64,
        )
        output["fold_summary"][method] = {
            "per_fold_bm_f1": values.tolist(),
            "mean_bm_f1": float(values.mean()),
            "sample_std_bm_f1": float(values.std(ddof=1)),
        }
    for control in ("tmparam", "tmflop"):
        differences = np.asarray(
            [
                output["fold_metrics"][f"fold_{fold}"]["pien"]["bm_f1"]
                - output["fold_metrics"][f"fold_{fold}"][control]["bm_f1"]
                for fold in range(5)
            ],
            dtype=np.float64,
        )
        positives = int((differences > 0).sum())
        tail = min(positives, 5 - positives)
        output["paired_fold_differences"][control] = {
            "per_fold_pien_minus_control": differences.tolist(),
            "mean": float(differences.mean()),
            "sample_std": float(differences.std(ddof=1)),
            "positive_folds": positives,
            "exact_two_sided_sign_permutation_p": (
                2.0
                * sum(math.comb(5, k) for k in range(tail + 1))
                / (2**5)
            ),
        }

    pooled: dict[str, dict[str, np.ndarray]] = {}
    for method in METHODS:
        items = predictions[method]
        pooled[method] = {
            key: np.concatenate([item[key] for item in items], axis=0)
            for key in items[0]
        }
    labels = pooled["pien"]["labels"].astype(np.int64)
    rng = np.random.default_rng(20261226)
    bootstrap_count = 10_000
    groups = [np.flatnonzero(labels == class_id) for class_id in range(7)]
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

    def budget_matrix(prediction: dict[str, np.ndarray]) -> np.ndarray:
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

    reference_bootstrap = budget_matrix(pooled["pien"])
    reference_bm = reference_bootstrap.mean(axis=1)
    output["pooled_out_of_fold"]["pien"] = metrics_from_prediction(
        pooled["pien"]
    )
    output["pooled_out_of_fold"]["pien"]["bootstrap_bm_f1_ci95"] = (
        np.quantile(reference_bm, [0.025, 0.975]).tolist()
    )
    output["pooled_out_of_fold"]["instances"] = int(len(labels))
    for control in ("tmparam", "tmflop"):
        candidate = metrics_from_prediction(pooled[control])
        candidate_bootstrap = budget_matrix(pooled[control])
        candidate_bm = candidate_bootstrap.mean(axis=1)
        difference = reference_bm - candidate_bm
        output["pooled_out_of_fold"][control] = candidate
        output["pooled_out_of_fold"][f"pien_minus_{control}"] = {
            "bm_f1_difference": (
                output["pooled_out_of_fold"]["pien"]["bm_f1"]
                - candidate["bm_f1"]
            ),
            "ci95": np.quantile(difference, [0.025, 0.975]).tolist(),
        }

    OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
