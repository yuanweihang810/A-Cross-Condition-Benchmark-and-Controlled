from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


CONDITIONS = ["dark", "bright", "lowres", "standard"]
ACTION_CONDITIONS = ["dark", "bright", "lowres"]


def official_cale_stats(image_path: Path) -> tuple[float, float]:
    """Reproduce the released CC-FER/CALE condition-inference rule.

    The official loader resizes the decoded grayscale image to 64 x 64 and
    computes mean intensity plus the mean absolute discrete Laplacian.
    """
    with Image.open(image_path) as image:
        gray = np.asarray(
            image.convert("L").resize((64, 64)), dtype=np.float32
        ) / 255.0
    mean = float(gray.mean())
    laplacian = float(
        np.abs(
            4.0 * gray[1:-1, 1:-1]
            - gray[:-2, 1:-1]
            - gray[2:, 1:-1]
            - gray[1:-1, :-2]
            - gray[1:-1, 2:]
        ).mean()
    )
    return mean, laplacian


def infer_condition_groups(
    records: list[dict], image_root: Path
) -> tuple[dict[str, dict], dict]:
    """Infer exactly five views per condition using the official rule.

    `records` must contain the 20 manifest rows for one instance.  The returned
    mapping is keyed by `file_id`.
    """
    if len(records) != 20:
        raise ValueError(f"Expected 20 views, received {len(records)}")
    originals = [row for row in records if str(row["is_original"]).lower() == "true"]
    if len(originals) != 1:
        raise ValueError(f"Expected one original view, received {len(originals)}")

    measured = []
    for row in records:
        path = image_root / row["relative_path"]
        mean, laplacian = official_cale_stats(path)
        measured.append((mean, laplacian, row))

    original_entry = next(entry for entry in measured if entry[2] is originals[0])
    rest = [entry for entry in measured if entry is not original_entry]
    by_brightness = sorted(rest, key=lambda entry: (entry[0], entry[2]["file_id"]))
    dark = by_brightness[:5]
    bright = by_brightness[-5:]
    middle = by_brightness[5:14]
    by_laplacian = sorted(middle, key=lambda entry: (entry[1], entry[2]["file_id"]))
    lowres = by_laplacian[:5]
    standard = by_laplacian[5:] + [original_entry]

    groups = {
        "dark": dark,
        "bright": bright,
        "lowres": lowres,
        "standard": standard,
    }
    if any(len(entries) != 5 for entries in groups.values()):
        raise RuntimeError("Official condition rule did not produce 4 x 5 views")

    # Deterministic replicate numbers are for auditing only.  They are random
    # geometry draws, not stable semantic geometry IDs across instances.
    output: dict[str, dict] = {}
    ranks: dict[str, int] = {}
    for condition in CONDITIONS:
        entries = sorted(groups[condition], key=lambda entry: entry[2]["file_id"])
        for replicate, (mean, laplacian, row) in enumerate(entries, 1):
            file_id = row["file_id"]
            output[file_id] = {
                **row,
                "condition": condition,
                "action_id": (
                    ACTION_CONDITIONS.index(condition)
                    if condition in ACTION_CONDITIONS
                    else -1
                ),
                "condition_replicate": replicate,
                "official_mean_64": mean,
                "official_laplacian_64": laplacian,
                "factor_source": "official_cale_release_rule",
                "factor_confidence": "rule_defined_not_generation_log",
            }
            ranks[file_id] = replicate

    # The generator sampled affine parameters independently per generated view.
    # These audit margins quantify whether the rule's rank boundaries are clear.
    def boundary_gap(low_entries, high_entries, index: int, key) -> float:
        a = key(low_entries[-1])
        b = key(high_entries[0])
        return float(abs(b - a))

    mean_key = lambda entry: entry[0]  # noqa: E731
    lap_key = lambda entry: entry[1]  # noqa: E731
    audit = {
        "brightness_gap_dark_rest": boundary_gap(
            sorted(by_brightness[:5], key=mean_key),
            sorted(by_brightness[5:], key=mean_key),
            0,
            mean_key,
        ),
        "brightness_gap_rest_bright": boundary_gap(
            sorted(by_brightness[:14], key=mean_key),
            sorted(by_brightness[14:], key=mean_key),
            0,
            mean_key,
        ),
        "laplacian_gap_lowres_standard": boundary_gap(
            sorted(by_laplacian[:5], key=lap_key),
            sorted(by_laplacian[5:], key=lap_key),
            1,
            lap_key,
        ),
    }
    return output, audit


def build_factor_manifest(project_root: Path) -> dict:
    """Assign the official rule-defined imaging condition to every view."""
    manifest_path = project_root / "data/manifests/manifest_all.csv"
    image_root = project_root / "data/extracted/main"
    output_dir = project_root / "data/manifests"

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["instance_id"]].append(row)

    recovered: dict[str, dict] = {}
    audits: dict[str, dict] = {}
    failures = []
    for instance_id, instance_rows in sorted(grouped.items()):
        try:
            mapping, audit = infer_condition_groups(instance_rows, image_root)
            recovered.update(mapping)
            audits[instance_id] = audit
        except Exception as exc:  # pragma: no cover - reported in output ledger
            failures.append(f"{instance_id}: {type(exc).__name__}: {exc}")

    fields = [
        "file_id",
        "instance_id",
        "source_group_id",
        "class",
        "split",
        "view_id",
        "is_original",
        "relative_path",
        "condition",
        "action_id",
        "condition_replicate",
        "official_mean_64",
        "official_laplacian_64",
        "factor_source",
        "factor_confidence",
    ]
    output_rows = [recovered[row["file_id"]] for row in rows if row["file_id"] in recovered]
    with (output_dir / "factor_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)

    by_instance_condition: dict[tuple[str, str], int] = Counter(
        (row["instance_id"], row["condition"]) for row in output_rows
    )
    counts_valid = (
        len(by_instance_condition) == 4 * len(grouped)
        and all(value == 5 for value in by_instance_condition.values())
    )
    originals_standard = all(
        row["condition"] == "standard"
        for row in output_rows
        if str(row["is_original"]).lower() == "true"
    )
    report = {
        "manifest_rows": len(rows),
        "mapped_rows": len(output_rows),
        "instances": len(grouped),
        "condition_counts": dict(
            sorted(Counter(row["condition"] for row in output_rows).items())
        ),
        "exactly_five_per_condition": counts_valid,
        "originals_forced_standard": originals_standard,
        "failures": failures,
        "factor_source": "official CALE release loader rule",
        "generation_log_available": False,
        "geometry_interpretation": (
            "The recovered local 20-view generator applies one independently "
            "sampled affine transform (rotation, translation and small scale) "
            "to each generated view. Therefore filenames do not encode five "
            "globally stable geometry IDs. Condition is the only supported "
            "cross-instance action semantics; replicate number is audit-only."
        ),
        "audit_margin_quantiles": {
            key: np.quantile([audit[key] for audit in audits.values()], [0, 0.05, 0.5, 0.95, 1]).tolist()
            for key in (
                "brightness_gap_dark_rest",
                "brightness_gap_rest_bright",
                "laplacian_gap_lowres_standard",
            )
        }
        if audits
        else {},
    }
    (output_dir / "factor_mapping_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
