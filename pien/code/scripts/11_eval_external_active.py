#!/usr/bin/env python3
import argparse
import json
import sys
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
from pien.training import evaluate_pien


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--intent-mode", default="normal")
    parser.add_argument("--stop-threshold", type=float, default=0.5)
    args = parser.parse_args()
    checkpoint = PROJECT_ROOT / "checkpoints/pien" / args.tag / "best.pt"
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
        with torch.no_grad():
            model.state_class_head.weight.zero_()
            model.state_class_head.bias.zero_()
    has_stop_head = any(
        key.startswith("stop_head.") for key in state["model"]
    )
    model.eval()
    active = np.load(
        PROJECT_ROOT / "data/features/affectnet_active" / f"{args.split}.npz"
    )
    bank = {
        "features": active["features"],
        "labels": active["labels"],
        "instance_ids": active["instance_ids"].tolist(),
    }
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
    )
    output_dir = PROJECT_ROOT / "results/pien/external_active"
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"probabilities_b{budget}": value
        for budget, value in result["probabilities"].items()
    }
    arrays["labels"] = bank["labels"]
    np.savez_compressed(
        output_dir / f"{args.tag}_{args.split}_{args.intent_mode}_predictions.npz",
        **arrays,
    )
    json_result = {
        key: value for key, value in result.items() if key != "probabilities"
    }
    payload = {
        "tag": args.tag,
        "split": args.split,
        "intent_mode": args.intent_mode,
        "checkpoint_epoch": state["epoch"],
        "result": json_result,
    }
    (output_dir / f"{args.tag}_{args.split}_{args.intent_mode}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
