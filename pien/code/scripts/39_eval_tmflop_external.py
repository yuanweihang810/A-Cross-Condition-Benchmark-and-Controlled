#!/usr/bin/env python3
"""Evaluate TM-flop AffectNet stress-test checkpoints on validation/test."""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("python")
EVAL_SCRIPT = PROJECT_ROOT / "code/scripts/02_eval_pien.py"
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
LOG_DIR = PROJECT_ROOT / "logs/supplementary_20261226/tmflop_external_eval"


def run_one(seed: int, split: str) -> tuple[str, int, float]:
    tag = f"tmflop_ext10_v1_seed{seed}"
    output = EVAL_DIR / f"{tag}_{split}_normal.json"
    if output.exists() and output.stat().st_size > 0:
        return f"{tag}:{split}", 0, 0.0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        str(PYTHON),
        str(EVAL_SCRIPT),
        "--tag",
        tag,
        "--split",
        split,
        "--feature-set",
        "affectnet_active",
        "--seeds",
        "0",
        "1",
        "2",
        "3",
        "4",
    ]
    if split == "test":
        command.append("--unlock-test")
    started = time.time()
    with (LOG_DIR / f"seed{seed}_{split}.log").open(
        "w", encoding="utf-8"
    ) as handle:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return f"{tag}:{split}", result.returncode, time.time() - started


def main() -> None:
    tasks = [
        (seed, split)
        for seed in range(5)
        for split in ("val", "test")
    ]
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(run_one, *task): task for task in tasks
        }
        for future in as_completed(futures):
            name, returncode, elapsed = future.result()
            print(
                f"{name}\treturncode={returncode}\telapsed={elapsed:.1f}s",
                flush=True,
            )
            if returncode:
                failures.append((name, returncode))
    if failures:
        raise SystemExit(f"Failed tasks: {failures}")


if __name__ == "__main__":
    main()
