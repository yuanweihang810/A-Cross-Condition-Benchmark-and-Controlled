#!/usr/bin/env python3
"""Render Hamming-distance <=2 CC-FER/AffectNet candidates for visual audit."""

from __future__ import annotations

import json
import csv
from pathlib import Path

from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT = (
    PROJECT_ROOT
    / "results/pien/supplementary_cross_dataset_duplicate_audit.json"
)
OUTPUT = PROJECT_ROOT / "results/pien/cross_dataset_hamming2_candidates.png"


def main() -> None:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    matches = audit["hamming_le_2"]
    ccf_paths = {}
    with (
        PROJECT_ROOT / "data/manifests/factor_manifest.csv"
    ).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["is_original"] == "True":
                ccf_paths[row["instance_id"]] = row["relative_path"]
    tile = 220
    label_h = 34
    sheet = Image.new(
        "RGB",
        (tile * 2 + 30, len(matches) * (tile + label_h) + 20),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for index, match in enumerate(matches):
        y = 10 + index * (tile + label_h)
        ccf_path = (
            PROJECT_ROOT
            / "data/extracted/main"
            / ccf_paths[match["ccfer_instance_id"]]
        )
        affect_path = (
            PROJECT_ROOT / "data/affectnet8" / match["affectnet_path"]
        )
        with Image.open(ccf_path) as image:
            left = image.convert("RGB")
            left.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        with Image.open(affect_path) as image:
            right = image.convert("RGB")
            right.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        sheet.paste(left, (10, y + label_h))
        sheet.paste(right, (tile + 20, y + label_h))
        draw.text(
            (10, y),
            f"{index+1}. CC-FER: {match['ccfer_instance_id']} ({match['ccfer_split']})",
            fill="black",
        )
        draw.text(
            (tile + 20, y),
            f"AffectNet: {match['affectnet_path']} d={match['distance']}",
            fill="black",
        )
    sheet.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
