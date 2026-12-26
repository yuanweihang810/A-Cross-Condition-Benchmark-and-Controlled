#!/usr/bin/env python3
"""Evaluate existing five-seed ablation checkpoints on the locked CC-FER test.

This script only runs inference with checkpoints already produced by the
original experiments. It does not retrain or alter any existing checkpoint.
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("python")
EVAL_SCRIPT = PROJECT_ROOT / "code/scripts/02_eval_pien.py"
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
LOG_DIR = PROJECT_ROOT / "logs/supplementary_20261226"

FAMILIES = (
    "gru_aff_v1",
    "causalconv_aff_v1",
    "probaverage_aff_v1",
    "logpool_aff_v1",
    "nonovelty_aff_v1",
    "pien_ref20",
)


def evaluate(tag: str) -> tuple[str, int, float]:
    output = EVAL_DIR / f"{tag}_test_normal.json"
    if output.exists() and output.stat().st_size > 0:
        return tag, 0, 0.0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    task_log = LOG_DIR / f"{tag}_test.log"
    command = [
        str(PYTHON),
        str(EVAL_SCRIPT),
        "--tag",
        tag,
        "--split",
        "test",
        "--unlock-test",
        "--feature-set",
        "affectnet",
        "--seeds",
        "0",
        "1",
        "2",
        "3",
        "4",
    ]
    import time

    started = time.time()
    with task_log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return tag, result.returncode, time.time() - started


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [
        f"{family}_seed{seed}"
        for family in FAMILIES
        for seed in range(5)
    ]
    failures: list[tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(evaluate, tag): tag for tag in tasks}
        for future in as_completed(futures):
            tag, returncode, elapsed = future.result()
            print(
                f"{tag}\treturncode={returncode}\telapsed={elapsed:.1f}s",
                flush=True,
            )
            if returncode:
                failures.append((tag, returncode))
    if failures:
        raise SystemExit(f"Failed tasks: {failures}")


if __name__ == "__main__":
    main()
