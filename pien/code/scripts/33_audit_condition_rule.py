#!/usr/bin/env python3
"""Quantify the stability of CC-FER's rule-derived observable strata.

Generation logs are unavailable, so this is a boundary/separation audit, not
a ground-truth confusion matrix.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT_ROOT / "data/manifests/factor_manifest.csv"
OUTPUT = (
    PROJECT_ROOT
    / "results/pien/supplementary_condition_rule_audit.json"
)


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
        "min": float(array.min()),
        "q05": float(np.quantile(array, 0.05)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.quantile(array, 0.50)),
        "q75": float(np.quantile(array, 0.75)),
        "q95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def main() -> None:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            groups[row["source_group_id"]].append(row)

    brightness_by_condition: dict[str, list[float]] = defaultdict(list)
    laplacian_by_condition: dict[str, list[float]] = defaultdict(list)
    dark_middle_gaps = []
    bright_middle_gaps = []
    lowres_standard_gaps = []
    lowres_high_brightness = []
    zero_gap_counts = {"dark_middle": 0, "middle_bright": 0, "lowres_standard": 0}
    instance_count = 0

    for rows in groups.values():
        transformed = [row for row in rows if row["is_original"] == "False"]
        if len(transformed) != 19:
            raise RuntimeError(
                f"Expected 19 transformed views, got {len(transformed)}"
            )
        for row in rows:
            condition = row["condition"]
            brightness_by_condition[condition].append(
                float(row["official_mean_64"])
            )
            laplacian_by_condition[condition].append(
                float(row["official_laplacian_64"])
            )

        by_brightness = sorted(
            transformed,
            key=lambda row: float(row["official_mean_64"]),
        )
        dark = by_brightness[:5]
        middle = by_brightness[5:14]
        bright = by_brightness[14:]
        dark_middle_gap = (
            float(middle[0]["official_mean_64"])
            - float(dark[-1]["official_mean_64"])
        )
        middle_bright_gap = (
            float(bright[0]["official_mean_64"])
            - float(middle[-1]["official_mean_64"])
        )
        dark_middle_gaps.append(dark_middle_gap)
        bright_middle_gaps.append(middle_bright_gap)
        zero_gap_counts["dark_middle"] += int(dark_middle_gap <= 0)
        zero_gap_counts["middle_bright"] += int(middle_bright_gap <= 0)

        by_laplacian = sorted(
            middle,
            key=lambda row: float(row["official_laplacian_64"]),
        )
        lowres = by_laplacian[:5]
        standard = by_laplacian[5:]
        lowres_standard_gap = (
            float(standard[0]["official_laplacian_64"])
            - float(lowres[-1]["official_laplacian_64"])
        )
        lowres_standard_gaps.append(lowres_standard_gap)
        zero_gap_counts["lowres_standard"] += int(
            lowres_standard_gap <= 0
        )

        brightness_median = float(
            np.median(
                [float(row["official_mean_64"]) for row in transformed]
            )
        )
        lowres_high_brightness.extend(
            float(row["official_mean_64"]) > brightness_median
            for row in lowres
        )
        instance_count += 1

    output = {
        "source_groups": instance_count,
        "manifest_views": int(
            sum(len(value) for value in brightness_by_condition.values())
        ),
        "ground_truth_generation_log_available": False,
        "interpretation": (
            "rule-derived observable strata; no ground-truth confusion matrix "
            "can be computed without saved generation labels"
        ),
        "per_condition_brightness": {
            condition: quantiles(values)
            for condition, values in sorted(brightness_by_condition.items())
        },
        "per_condition_laplacian": {
            condition: quantiles(values)
            for condition, values in sorted(laplacian_by_condition.items())
        },
        "within_instance_boundary_gaps": {
            "dark_middle_brightness": quantiles(dark_middle_gaps),
            "middle_bright_brightness": quantiles(bright_middle_gaps),
            "lowres_standard_laplacian": quantiles(lowres_standard_gaps),
            "nonpositive_gap_counts": zero_gap_counts,
        },
        "lowres_views_above_instance_brightness_median": {
            "count": int(sum(lowres_high_brightness)),
            "fraction": float(np.mean(lowres_high_brightness)),
        },
    }
    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
