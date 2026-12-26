#!/usr/bin/env python3
"""Evaluate matched temporal cores under model, cyclic, and random policies.

The cyclic and random policies are generated independently of the model from
the same episode seed, yielding identical action trajectories for PIEN,
TM-param, and TM-flop within each episode.
"""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("python")
EVAL_SCRIPT = PROJECT_ROOT / "code/scripts/02_eval_pien.py"
EVAL_DIR = PROJECT_ROOT / "results/pien/evaluations"
LOG_DIR = PROJECT_ROOT / "logs/supplementary_20261226/fixed_action_policies"

TAGS = {
    "pien": [
        "pien_aff_v1_seed0",
        "pien_aff_final_seed1",
        "pien_aff_final_seed2",
        "pien_aff_final_seed3",
        "pien_aff_final_seed4",
    ],
    "tm_param": [f"tmv1_param_seed{seed}" for seed in range(5)],
    "tm_flop": [f"tmv1_flop_seed{seed}" for seed in range(5)],
}
POLICIES = ("cyclic", "random_fixed")


def run_one(tag: str, split: str, policy: str) -> tuple[str, int, float]:
    output = EVAL_DIR / f"{tag}_{split}_normal_{policy}.json"
    if output.exists() and output.stat().st_size > 0:
        return f"{tag}:{split}:{policy}", 0, 0.0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{tag}_{split}_{policy}.log"
    command = [
        str(PYTHON),
        str(EVAL_SCRIPT),
        "--tag",
        tag,
        "--split",
        split,
        "--feature-set",
        "affectnet",
        "--seeds",
        "0",
        "1",
        "2",
        "3",
        "4",
        "--action-policy",
        policy,
    ]
    if split == "test":
        command.append("--unlock-test")
    started = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return f"{tag}:{split}:{policy}", completed.returncode, time.time() - started


def main() -> None:
    tasks = [
        (tag, split, policy)
        for split in ("val", "test")
        for policy in POLICIES
        for family_tags in TAGS.values()
        for tag in family_tags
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
