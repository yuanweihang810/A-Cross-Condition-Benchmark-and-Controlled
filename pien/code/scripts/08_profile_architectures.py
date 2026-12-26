#!/usr/bin/env python3
import json
import sys
import time
from pathlib import Path

import torch
from torchvision.models import convnext_tiny
from torch.utils.flop_counter import FlopCounterMode

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))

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
            e, deficit = model.encode_intent_evidence(state, alpha, risk)
            intent = model.generate_goal_intent(e, deficit)
            effects = model.world_intent_effect(state)
            model.effect_compatibility_logits(intent, effects)
            if model.use_stop:
                model.stop_probability(deficit)
        count += 1
    return probability


def profile(model, device, repeats=500):
    features = torch.randn(5, 768, device=device)
    model.eval()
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
    milliseconds = start.elapsed_time(end) / repeats
    return milliseconds


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda")
    results = {}
    for profile_name, state_residual, stop in (
        ("with_residual_stop", True, True),
        ("pure_architecture_no_residual_no_stop", False, False),
    ):
        results[profile_name] = {}
        for variant in (
            "pien",
            "transformer_matched",
            "transformer_flop_matched",
        ):
            model = PIEN(
                variant,
                use_state_residual=state_residual,
                use_stop=stop,
            ).to(device)
            total = sum(parameter.numel() for parameter in model.parameters())
            temporal = sum(
                parameter.numel()
                for name, parameter in model.named_parameters()
                if (
                    variant == "pien"
                    and name.startswith(("gate.", "candidate.", "log_rate"))
                )
                or (
                    variant in {"transformer_matched", "transformer_flop_matched"}
                    and name.startswith(("temporal_attention.", "time_position"))
                )
            )
            results[profile_name][variant] = {
                "parameters_core": total,
                "parameters_temporal": temporal,
                "parameters_nontemporal": total - temporal,
                "latency_ms_5view_feature_episode": profile(model, device),
            }
            with FlopCounterMode(display=False) as counter:
                run_episode(model, torch.randn(5, 768, device=device), device)
            results[profile_name][variant]["flops_5view_feature_episode"] = int(
                counter.get_total_flops()
            )

    # Shared frozen pure-convolution trunk, measured separately because it is
    # identical for both compared models and can be cached once.
    trunk = convnext_tiny(weights=None).to(device).eval()
    image = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(20):
            trunk(image)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(200):
            trunk(image)
        end.record()
        torch.cuda.synchronize()
    results["shared_convnext_tiny"] = {
        "parameters": sum(parameter.numel() for parameter in trunk.parameters()),
        "latency_ms_per_view_uncached": start.elapsed_time(end) / 200,
    }
    print(json.dumps(results, indent=2))
