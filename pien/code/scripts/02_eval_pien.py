#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists() or (p / "data/features/convnext_tiny_imagenet/train.npz").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.model import PIEN
from pien.training import evaluate_pien, load_factor_map, load_split_bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument(
        "--intent-mode",
        choices=["normal", "zero", "random", "opposite"],
        default="normal",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument(
        "--feature-set",
        choices=[
            "imagenet",
            "affectnet",
            "ccfer",
            "affectnet_active",
            "ccfer_cv_f0",
            "ccfer_cv_f1",
            "ccfer_cv_f2",
            "ccfer_cv_f3",
            "ccfer_cv_f4",
            "ccfer_nested_f0",
            "ccfer_nested_f1",
            "ccfer_nested_f2",
            "ccfer_nested_f3",
            "ccfer_nested_f4",
        ],
        default="imagenet",
    )
    parser.add_argument("--stop-threshold", type=float, default=0.5)
    parser.add_argument(
        "--action-policy",
        choices=["model", "cyclic", "random_fixed"],
        default="model",
    )
    args = parser.parse_args()
    if args.split == "test" and not args.unlock_test:
        raise SystemExit("Fixed test is locked.")
    checkpoint = (
        PROJECT_ROOT / "checkpoints/pien" / args.tag / "best.pt"
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = PIEN(
        variant=state["variant"],
        state_dim=state.get("state_dim", 192),
        intent_dim=state.get("intent_dim", 16),
        # Released legacy checkpoints contain only the core-only state dict
        # and omit these metadata fields. Default missing fields to the
        # evidence-only readout used by the released checkpoints.
        use_state_residual=state.get("use_state_residual", False),
        use_stop=state.get("use_stop", False),
        time_core=state.get("time_core", "ssm"),
        evidence_mode=state.get("evidence_mode", "dirichlet"),
        use_novelty=state.get("use_novelty", True),
        use_heteroscedastic=state.get("use_heteroscedastic", True),
    ).to("cuda")
    model.load_state_dict(state["model"], strict=False)
    has_stop_head = any(
        key.startswith("stop_head.") for key in state["model"].keys()
    )
    if hasattr(model, "state_class_head") and not any(
        key.startswith("state_class_head.") for key in state["model"].keys()
    ):
        # Backward compatibility for pre-residual checkpoints: exact identity
        # fallback to the Dirichlet evidence readout.
        with torch.no_grad():
            model.state_class_head.weight.zero_()
            model.state_class_head.bias.zero_()
    model.eval()
    factor_map = load_factor_map(PROJECT_ROOT / "data/manifests/factor_manifest.csv")
    feature_name = {
        "imagenet": "convnext_tiny_imagenet",
        "affectnet": "convnext_tiny_affectnet",
        "ccfer": "convnext_tiny_ccfer",
        "affectnet_active": "affectnet_active",
        "ccfer_cv_f0": "ccfer_cv_f0",
        "ccfer_cv_f1": "ccfer_cv_f1",
        "ccfer_cv_f2": "ccfer_cv_f2",
        "ccfer_cv_f3": "ccfer_cv_f3",
        "ccfer_cv_f4": "ccfer_cv_f4",
        "ccfer_nested_f0": "ccfer_nested_f0",
        "ccfer_nested_f1": "ccfer_nested_f1",
        "ccfer_nested_f2": "ccfer_nested_f2",
        "ccfer_nested_f3": "ccfer_nested_f3",
        "ccfer_nested_f4": "ccfer_nested_f4",
    }[args.feature_set]
    bank = load_split_bank(
        PROJECT_ROOT / "data/features" / feature_name,
        args.split,
        factor_map,
    )
    result = evaluate_pien(
        model,
        bank,
        torch.device("cuda"),
        seeds=args.seeds,
        start_conditions=[0, 1, 2],
        budgets=[1, 2, 3, 4, 5],
        intent_mode=args.intent_mode,
        include_arrays=True,
        use_stop_head=has_stop_head,
        stop_threshold=args.stop_threshold,
        action_policy=args.action_policy,
    )
    output_dir = PROJECT_ROOT / "results/pien/evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.intent_mode
    if args.action_policy != "model":
        suffix += f"_{args.action_policy}"
    output = output_dir / f"{args.tag}_{args.split}_{suffix}.json"
    arrays = {
        "probabilities_b" + key: value
        for key, value in result["probabilities"].items()
    }
    arrays["labels"] = bank["labels"]
    json_result = {
        key: value for key, value in result.items() if key != "probabilities"
    }
    payload = {
        "checkpoint_epoch": state["epoch"],
        "variant": state["variant"],
        "result": json_result,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    import numpy as np

    np.savez_compressed(
        output_dir / f"{args.tag}_{args.split}_{suffix}_predictions.npz",
        **arrays,
    )
    print(json.dumps(payload, indent=2))
