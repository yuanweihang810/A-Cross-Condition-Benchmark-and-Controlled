#!/usr/bin/env python3
"""Train a core-parameter-matched GRU across five paired seeds.

The GRU state width is 185, yielding 814,155 trainable core parameters versus
815,526 for PIEN state width 192 (0.17% difference), while preserving the same
training recipe.
"""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("python")
TRAIN_SCRIPT = PROJECT_ROOT / "code/scripts/01_train_pien.py"
LOG_DIR = PROJECT_ROOT / "logs/supplementary_20261226/param_matched_gru"


def run_seed(seed: int) -> tuple[int, int, float]:
    tag = f"gru_param185_v1_seed{seed}"
    checkpoint = PROJECT_ROOT / "checkpoints/pien" / tag / "best.pt"
    if checkpoint.exists() and checkpoint.stat().st_size > 0:
        return seed, 0, 0.0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        str(PYTHON),
        str(TRAIN_SCRIPT),
        "--variant",
        "pien",
        "--seed",
        str(seed),
        "--epochs",
        "30",
        "--sadl-weight",
        "0.01",
        "--feature-set",
        "affectnet",
        "--state-dim",
        "185",
        "--no-state-residual",
        "--no-stop",
        "--time-core",
        "gru",
        "--tag",
        tag,
    ]
    started = time.time()
    with (LOG_DIR / f"seed{seed}.log").open(
        "w", encoding="utf-8"
    ) as handle:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return seed, result.returncode, time.time() - started


def main() -> None:
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run_seed, seed) for seed in range(5)]
        for future in as_completed(futures):
            seed, returncode, elapsed = future.result()
            print(
                f"seed={seed}\treturncode={returncode}\telapsed={elapsed:.1f}s",
                flush=True,
            )
            if returncode:
                failures.append((seed, returncode))
    if failures:
        raise SystemExit(f"Failed seeds: {failures}")


if __name__ == "__main__":
    main()
