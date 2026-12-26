#!/usr/bin/env python3
"""Profile parameter-matched and original-width GRU temporal cores."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "code/src"))
from pien.model import PIEN


def run_episode(model, features, device):
    state, alpha = model.initial_state(1, device)
    count = torch.zeros(1, device=device, dtype=torch.long)
    for step in range(5):
        state, alpha = model.observe(
            state, alpha, count, features[step].unsqueeze(0)
        )
        probability, risk = model.readout(state, alpha)
        if step < 4:
            e, deficit = model.encode_intent_evidence(
                state, alpha, risk
            )
            intent = model.generate_goal_intent(e, deficit)
            effects = model.world_intent_effect(state)
            model.effect_compatibility_logits(intent, effects)
        count += 1
    return probability


def profile(model, device, repeats=500):
    features = torch.randn(5, 768, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(20):
            run_episode(model, features, device)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            run_episode(model, features, device)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    output = {}
    configs = {
        "pien_ssm192": dict(time_core="ssm", state_dim=192),
        "gru_state192": dict(time_core="gru", state_dim=192),
        "gru_state185_matched": dict(time_core="gru", state_dim=185),
    }
    for name, config in configs.items():
        model = PIEN(
            variant="pien",
            use_state_residual=False,
            use_stop=False,
            use_heteroscedastic=True,
            **config,
        ).to(device)
        temporal_prefixes = (
            ("gate.", "candidate.", "log_rate")
            if config["time_core"] == "ssm"
            else ("gru_input.", "gru_cell.")
        )
        total_parameters = model.trainable_parameters()
        temporal_parameters = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if name.startswith(temporal_prefixes)
        )
        output[name] = {
            "config": config,
            "core_parameters": total_parameters,
            "temporal_parameters": temporal_parameters,
            "nontemporal_parameters": (
                total_parameters - temporal_parameters
            ),
            "latency_ms_5view_feature_episode": profile(model, device),
        }
        with FlopCounterMode(display=False) as counter:
            run_episode(model, torch.randn(5, 768, device=device), device)
        output[name]["flops_5view_feature_episode"] = int(
            counter.get_total_flops()
        )
    path = PROJECT_ROOT / "results/pien/parameter_matched_gru_profile.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
