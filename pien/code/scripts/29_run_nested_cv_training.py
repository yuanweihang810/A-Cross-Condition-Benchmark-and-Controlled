#!/usr/bin/env python3
"""Train nested source-group CV models with training-only checkpoint selection."""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("python")
TRAIN_SCRIPT = PROJECT_ROOT / "code/scripts/01_train_pien.py"
LOG_DIR = PROJECT_ROOT / "logs/supplementary_20261226/nested_cv_training"

METHODS = {
    "pien": "pien",
    "tmparam": "transformer_matched",
    "tmflop": "transformer_flop_matched",
}


def run_task(fold: int, method: str) -> tuple[str, int, float]:
    variant = METHODS[method]
    tag = f"nested_{method}_f{fold}_s0"
    checkpoint = PROJECT_ROOT / "checkpoints/pien" / tag / "best.pt"
    if checkpoint.exists() and checkpoint.stat().st_size > 0:
        return tag, 0, 0.0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        str(PYTHON),
        str(TRAIN_SCRIPT),
        "--variant",
        variant,
        "--seed",
        "0",
        "--epochs",
        "30",
        "--sadl-weight",
        "0.01",
        "--feature-set",
        f"ccfer_nested_f{fold}",
        "--no-state-residual",
        "--no-stop",
        "--tag",
        tag,
    ]
    started = time.time()
    with (LOG_DIR / f"{tag}.log").open(
        "w", encoding="utf-8"
    ) as handle:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return tag, completed.returncode, time.time() - started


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
