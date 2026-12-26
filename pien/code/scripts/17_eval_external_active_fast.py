#!/usr/bin/env python3
"""Batched, deterministic evaluation for core-only and STOP-enabled protocols.

This is output-equivalent to ``11_eval_external_active.py`` for normal-intent
PIEN and Transformer-matched checkpoints without a STOP head, while batching
independent instances across the temporal core.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists() or (p / "data/features/affectnet_active/test.npz").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.model import PIEN
from pien.training import (
    ece_score,
    load_factor_map,
    load_split_bank,
    macro_metrics,
)


def load_model(tag: str) -> tuple[PIEN, dict, bool]:
    checkpoint = PROJECT_ROOT / "checkpoints/pien" / tag / "best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = PIEN(
        variant=state["variant"],
        state_dim=state.get("state_dim", 192),
        intent_dim=state.get("intent_dim", 16),
        use_state_residual=state.get("use_state_residual", True),
        use_stop=state.get("use_stop", True),
        time_core=state.get("time_core", "ssm"),
        evidence_mode=state.get("evidence_mode", "dirichlet"),
        use_novelty=state.get("use_novelty", True),
        use_heteroscedastic=state.get("use_heteroscedastic", True),
    ).to("cuda")
    model.load_state_dict(state["model"], strict=False)
    if hasattr(model, "state_class_head") and not any(
        key.startswith("state_class_head.") for key in state["model"]
    ):
        # Backward compatibility for pre-residual checkpoints: exact identity
        # fallback to the Dirichlet evidence readout.
        with torch.no_grad():
            model.state_class_head.weight.zero_()
            model.state_class_head.bias.zero_()
    has_stop_head = any(
        key.startswith("stop_head.") for key in state["model"]
    )
    model.eval()
    return model, state, has_stop_head


def evaluate_batched(
    model: PIEN,
    features: np.ndarray,
    labels: np.ndarray,
    instance_ids: list[str],
    *,
    batch_size: int,
    seeds: list[int],
    start_conditions: list[int],
    use_stop_head: bool,
    stop_threshold: float,
) -> dict:
    instance_count = len(labels)
    probabilities = {
        budget: np.zeros((instance_count, 7), dtype=np.float64)
        for budget in range(1, 6)
    }
    action_counts: Counter[int] = Counter()
    starts = [(seed, start) for seed in seeds for start in start_conditions]
    starts_count = len(starts)

    with torch.no_grad():
        for offset in range(0, instance_count, batch_size):
            stop = min(offset + batch_size, instance_count)
            local_count = stop - offset
            local_features_np = features[offset:stop]
            local_features = torch.from_numpy(local_features_np).to("cuda")

            for evaluation_seed, start_condition in starts:
                rngs = [
                    np.random.default_rng(
                        evaluation_seed * 1_000_003
                        + start_condition * 10_007
                        + sum(map(ord, instance_ids[offset + item]))
                    )
                    for item in range(local_count)
                ]
                used = np.zeros((local_count, 3, 5), dtype=bool)
                first_replicate = np.asarray(
                    [int(rng.integers(0, 5)) for rng in rngs],
                    dtype=np.int64,
                )
                first_action = np.full(local_count, start_condition, dtype=np.int64)
                used[np.arange(local_count), first_action, first_replicate] = True
                indices = torch.from_numpy(first_replicate).to("cuda")
                # Select action-conditioned features explicitly to preserve
                # batch-independent indexing semantics.
                current_feature = local_features[
                    torch.arange(local_count, device="cuda"),
                    torch.from_numpy(first_action).to("cuda"),
                    indices,
                ]
                state, alpha = model.initial_state(local_count, torch.device("cuda"))
                observation_count = torch.zeros(
                    local_count, device="cuda", dtype=torch.long
                )
                state, alpha = model.observe(
                    state, alpha, observation_count, current_feature
                )
                observation_count += 1
                active = np.ones(local_count, dtype=bool)
                frozen_probability = np.zeros(
                    (local_count, 7), dtype=np.float32
                )

                for budget in range(1, 6):
                    probability, risk_logit = model.readout(state, alpha)
                    live_probability = probability.cpu().numpy()
                    reported_probability = live_probability.copy()
                    reported_probability[~active] = frozen_probability[~active]
                    probabilities[budget][offset:stop] += (
                        reported_probability.astype(np.float64) / starts_count
                    )
                    if budget == 5:
                        break

                    if model.variant in {
                        "pien",
                        "transformer_matched",
                        "transformer_flop_matched",
                    }:
                        evidence_state, deficit = model.encode_intent_evidence(
                            state, alpha, risk_logit
                        )
                        intent = model.generate_goal_intent(
                            evidence_state, deficit
                        )
                        logits = model.effect_compatibility_logits(
                            intent, model.world_intent_effect(state)
                        )
                    else:
                        logits = model.direct_action_logits(state)
                    if (
                        use_stop_head
                        and model.use_stop
                        and hasattr(model, "stop_head")
                    ):
                        stop_now = (
                            model.stop_probability(deficit)
                            >= stop_threshold
                        ).cpu().numpy()
                        newly_stopped = active & stop_now
                        frozen_probability[newly_stopped] = live_probability[
                            newly_stopped
                        ]
                        active[newly_stopped] = False
                    actions = logits.argmax(dim=1).cpu().numpy()
                    next_actions = np.zeros(local_count, dtype=np.int64)
                    next_replicates = np.zeros(local_count, dtype=np.int64)
                    for item in range(local_count):
                        if not active[item]:
                            continue
                        action = int(actions[item])
                        available = [
                            replicate
                            for replicate in range(5)
                            if not used[item, action, replicate]
                        ]
                        if not available:
                            action = (action + 1) % 3
                            available = [
                                replicate
                                for replicate in range(5)
                                if not used[item, action, replicate]
                            ]
                        replicate = available[int(rngs[item].integers(len(available)))]
                        used[item, action, replicate] = True
                        next_actions[item] = action
                        next_replicates[item] = replicate
                        action_counts[action] += 1
                    current_feature = local_features[
                        torch.arange(local_count, device="cuda"),
                        torch.from_numpy(next_actions).to("cuda"),
                        torch.from_numpy(next_replicates).to("cuda"),
                    ]
                    state, alpha = model.observe(
                        state, alpha, observation_count, current_feature
                    )
                    observation_count += 1

    metrics = {}
    for budget in range(1, 6):
        score = macro_metrics(labels, probabilities[budget].astype(np.float32))
        score["ece"] = ece_score(
            labels, probabilities[budget].astype(np.float32)
        )
        metrics[str(budget)] = score
    au_fer = float(
        np.mean([metrics[str(budget)]["macro_f1"] for budget in range(1, 6)])
    )
    return {
        "metrics": metrics,
        "au_fer": au_fer,
        "action_counts": dict(sorted(action_counts.items())),
        "intent_mode": "normal",
        "instances": instance_count,
        "probabilities": {
            str(budget): probabilities[budget].astype(np.float32)
            for budget in range(1, 6)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output-tag", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument(
        "--feature-set",
        choices=[
            "affectnet_active",
            "convnext_tiny_affectnet",
            "ccfer_cv_f0",
            "ccfer_cv_f1",
            "ccfer_cv_f2",
            "ccfer_cv_f3",
            "ccfer_cv_f4",
        ],
        default="affectnet_active",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--stop-threshold", type=float, default=0.5)
    args = parser.parse_args()
    output_tag = args.output_tag or args.tag

    model, state, has_stop_head = load_model(args.tag)
    feature_dir = PROJECT_ROOT / "data/features" / args.feature_set
    if args.feature_set == "convnext_tiny_affectnet":
        bank = load_split_bank(
            feature_dir,
            args.split,
            load_factor_map(
                PROJECT_ROOT / "data/manifests/factor_manifest.csv"
            ),
        )
    else:
        archive = np.load(
            feature_dir / f"{args.split}.npz",
            allow_pickle=True,
        )
        bank = {
            "features": archive["features"],
            "labels": archive["labels"].astype(np.int64),
            "instance_ids": archive["instance_ids"].astype(str).tolist(),
        }
    result = evaluate_batched(
        model,
        bank["features"],
        bank["labels"].astype(np.int64),
        bank["instance_ids"],
        batch_size=args.batch_size,
        seeds=args.seeds,
        start_conditions=[0, 1, 2],
        use_stop_head=has_stop_head,
        stop_threshold=args.stop_threshold,
    )
    output_dir = (
        PROJECT_ROOT / "results/pien/external_active"
        if args.feature_set == "affectnet_active"
        else PROJECT_ROOT / "results/pien/evaluations"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"probabilities_b{budget}": probability
        for budget, probability in result["probabilities"].items()
    }
    arrays["labels"] = bank["labels"].astype(np.int64)
    np.savez_compressed(
        output_dir
        / f"{output_tag}_{args.split}_normal_predictions.npz",
        **arrays,
    )
    json_result = {
        key: value
        for key, value in result.items()
        if key != "probabilities"
    }
    payload = {
        "tag": output_tag,
        "checkpoint_tag": args.tag,
        "split": args.split,
        "feature_set": args.feature_set,
        "intent_mode": "normal",
        "checkpoint_epoch": state["epoch"],
        "evaluator": "batched_core_only_v1",
        "batch_size": args.batch_size,
        "evaluation_seeds": args.seeds,
        "use_stop_head": has_stop_head,
        "stop_threshold": args.stop_threshold,
        "result": json_result,
    }
    output_path = (
        output_dir / f"{output_tag}_{args.split}_normal.json"
    )
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
