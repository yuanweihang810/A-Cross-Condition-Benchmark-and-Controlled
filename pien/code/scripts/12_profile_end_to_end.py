#!/usr/bin/env python3
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.models import convnext_tiny

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.model import PIEN


def run_core(model, features, device):
    state, alpha = model.initial_state(features.shape[0], device)
    count = torch.zeros(
        features.shape[0], device=device, dtype=torch.long
    )
    for step in range(5):
        state, alpha = model.observe(state, alpha, count, features[:, step])
        probability, risk = model.readout(state, alpha)
        if step < 4:
            e, deficit = model.encode_intent_evidence(state, alpha, risk)
            intent = model.generate_goal_intent(e, deficit)
            model.effect_compatibility_logits(
                intent, model.world_intent_effect(state)
            )
        count += 1
    return probability


def run_full(model, trunk, images, device):
    feats = []
    for view in range(5):
        feats.append(trunk(images[:, view]))
    features = torch.stack(feats, dim=1)
    return run_core(model, features, device)


def measure(fn, repeats, warmup=10, episodes_per_call=1):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    start = time.perf_counter()
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    wall = time.perf_counter() - start
    array = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": float(array.mean()),
        "std_ms": float(array.std(ddof=1)),
        "ci95_low_ms": float(np.quantile(array, 0.025)),
        "ci95_high_ms": float(np.quantile(array, 0.975)),
        "episodes_per_second": float(
            repeats * episodes_per_call / wall
        ),
    }


if __name__ == "__main__":
    device = torch.device("cuda")
    trunk = convnext_tiny(weights=None).to(device).eval()
    trunk.classifier[-1] = torch.nn.Identity()
    results = {}
    with torch.no_grad():
        for variant in (
            "pien",
            "transformer_matched",
            "transformer_flop_matched",
        ):
            core = PIEN(
                variant,
                use_state_residual=False,
                use_stop=False,
            ).to(device).eval()
            entry = {
                "core_parameters": sum(p.numel() for p in core.parameters()),
                "batch_1": {},
                "batch_16": {},
            }
            for batch_size in (1, 16):
                features = torch.randn(
                    batch_size, 5, 768, device=device
                )
                images = torch.randn(
                    batch_size, 5, 3, 224, 224, device=device
                )
                repeats = 100 if batch_size == 1 else 30
                entry[f"batch_{batch_size}"]["cached_core"] = measure(
                    lambda: run_core(core, features, device),
                    repeats,
                    episodes_per_call=batch_size,
                )
                torch.cuda.reset_peak_memory_stats()
                entry[f"batch_{batch_size}"]["full_pipeline"] = measure(
                    lambda: run_full(core, trunk, images, device),
                    repeats,
                    episodes_per_call=batch_size,
                )
                entry[f"batch_{batch_size}"][
                    "full_pipeline_peak_allocated_mb"
                ] = float(torch.cuda.max_memory_allocated() / (1024**2))
            results[variant] = entry
    output = (
        Path(__file__).resolve().parents[2]
        / "results/pien/end_to_end_profile.json"
    )
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
