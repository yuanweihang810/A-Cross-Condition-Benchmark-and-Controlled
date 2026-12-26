#!/usr/bin/env python3
"""Evaluate nested-CV checkpoints once on each untouched outer test fold."""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("python")
EVAL_SCRIPT = PROJECT_ROOT / "code/scripts/02_eval_pien.py"
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
LOG_DIR = PROJECT_ROOT / "logs/supplementary_20261226/nested_cv_eval"
METHODS = ("pien", "tmparam", "tmflop")


def run_task(fold: int, method: str) -> tuple[str, int, float]:
    tag = f"nested_{method}_f{fold}_s0"
    output = EVAL_DIR / f"{tag}_test_normal.json"
    if output.exists() and output.stat().st_size > 0:
        return tag, 0, 0.0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        str(PYTHON),
        str(EVAL_SCRIPT),
        "--tag",
        tag,
        "--split",
        "test",
        "--unlock-test",
        "--feature-set",
        f"ccfer_nested_f{fold}",
        "--seeds",
        "0",
        "1",
        "2",
        "3",
        "4",
    ]
    started = time.time()
    with (LOG_DIR / f"{tag}.log").open(
        "w", encoding="utf-8"
    ) as handle:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return tag, result.returncode, time.time() - started


def main() -> None:
    tasks = [
        (fold, method)
        for fold in range(5)
        for method in METHODS
    ]
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(run_task, fold, method): (fold, method)
            for fold, method in tasks
        }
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
