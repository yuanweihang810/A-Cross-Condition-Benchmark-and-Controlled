#!/usr/bin/env python3
"""Audit exact and perceptual-hash overlap between CC-FER and AffectNet."""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CCFER_ROOT = PROJECT_ROOT / "data/extracted/main"
AFFECTNET_ROOT = PROJECT_ROOT / "data/affectnet8"
OUTPUT = (
    PROJECT_ROOT
    / "results/pien/supplementary_cross_dataset_duplicate_audit.json"
)


def image_hashes(path: Path) -> tuple[str, int]:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        payload = rgb.size[0].to_bytes(4, "little") + rgb.size[1].to_bytes(
            4, "little"
        )
        payload += rgb.tobytes()
        exact = hashlib.sha256(payload).hexdigest()
        gray = rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        array = np.asarray(gray, dtype=np.int16)
        bits = array[:, 1:] > array[:, :-1]
        value = 0
        for bit in bits.ravel():
            value = (value << 1) | int(bit)
    return exact, value


def image_hashes_string(path_string: str) -> tuple[str, int]:
    return image_hashes(Path(path_string))


def hamming_distances(reference: int, values: np.ndarray) -> np.ndarray:
    xor = values ^ np.uint64(reference)
    bytes_matrix = np.frombuffer(
        xor.astype("<u8").tobytes(), dtype=np.uint8
    ).reshape(-1, 8)
    return np.unpackbits(bytes_matrix, axis=1).sum(axis=1)


def main() -> None:
    ccf_rows = []
    with (
        PROJECT_ROOT / "data/manifests/factor_manifest.csv"
    ).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["is_original"] == "True":
                ccf_rows.append(row)

    affect_rows = []
    with (AFFECTNET_ROOT / "metadata.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        affect_rows.extend(csv.DictReader(handle))

    ccf_paths = [
        str(CCFER_ROOT / row["relative_path"]) for row in ccf_rows
    ]
    affect_paths = [
        str(AFFECTNET_ROOT / row["file"]) for row in affect_rows
    ]
    context = mp.get_context("fork")
    with context.Pool(processes=32) as pool:
        ccf_hashes = pool.map(
            image_hashes_string,
            ccf_paths,
            chunksize=4,
        )
        affect_hashes = pool.map(
            image_hashes_string,
            affect_paths,
            chunksize=16,
        )

    ccf = []
    for row, hashes in zip(ccf_rows, ccf_hashes):
        exact, dhash = hashes
        ccf.append(
            {
                "instance_id": row["instance_id"],
                "source_group_id": row["source_group_id"],
                "class": row["class"],
                "split": row["split"],
                "path": row["relative_path"],
                "exact": exact,
                "dhash": dhash,
            }
        )

    affect = []
    affect_dhash = np.empty(len(affect_rows), dtype=np.uint64)
    for index, (row, hashes) in enumerate(
        zip(affect_rows, affect_hashes)
    ):
        exact, dhash = hashes
        affect_dhash[index] = np.uint64(dhash)
        affect.append(
            {
                "path": row["file"],
                "split": row["split"],
                "label": int(row["label"]),
                "exact": exact,
            }
        )

    exact_index: dict[str, list[int]] = {}
    for index, row in enumerate(affect):
        exact_index.setdefault(row["exact"], []).append(index)

    matches = {"hamming_0": [], "hamming_le_2": [], "hamming_le_4": []}
    exact_matches = []
    for reference in ccf:
        for index in exact_index.get(reference["exact"], []):
            exact_matches.append(
                {
                    "ccfer_instance_id": reference["instance_id"],
                    "ccfer_split": reference["split"],
                    "affectnet_path": affect[index]["path"],
                    "affectnet_split": affect[index]["split"],
                }
            )
        distances = hamming_distances(reference["dhash"], affect_dhash)
        for threshold, key in (
            (0, "hamming_0"),
            (2, "hamming_le_2"),
            (4, "hamming_le_4"),
        ):
            indices = np.flatnonzero(distances <= threshold)
            for index in indices:
                matches[key].append(
                    {
                        "ccfer_instance_id": reference["instance_id"],
                        "ccfer_class": reference["class"],
                        "ccfer_split": reference["split"],
                        "affectnet_path": affect[index]["path"],
                        "affectnet_split": affect[index]["split"],
                        "distance": int(distances[index]),
                    }
                )

    output = {
        "protocol": (
            "decoded RGB pixel SHA-256 plus 64-bit difference hash between "
            "CC-FER original views and AffectNet8 images"
        ),
        "ccfer_original_images": len(ccf),
        "affectnet_images": len(affect),
        "caution": (
            "perceptual-hash matches are candidate near duplicates and "
            "require visual confirmation; exact matches are decoded-pixel "
            "identical"
        ),
        "counts": {
            "exact": len(exact_matches),
            "hamming_0": len(matches["hamming_0"]),
            "hamming_le_2": len(matches["hamming_le_2"]),
            "hamming_le_4": len(matches["hamming_le_4"]),
        },
        "exact_matches": exact_matches[:200],
        "hamming_0": matches["hamming_0"][:200],
        "hamming_le_2": matches["hamming_le_2"][:200],
        "hamming_le_4": matches["hamming_le_4"][:200],
    }
    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
