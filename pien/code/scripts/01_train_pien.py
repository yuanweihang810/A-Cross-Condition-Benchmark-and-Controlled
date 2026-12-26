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

from pien.training import train_pien


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=[
            "pien",
            "direct_q",
            "w_greedy",
            "transformer_matched",
            "transformer_flop_matched",
        ],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--sadl-weight", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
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
    parser.add_argument("--state-dim", type=int, default=192)
    parser.add_argument("--intent-dim", type=int, default=16)
    parser.add_argument("--no-state-residual", action="store_true")
    parser.add_argument("--no-stop", action="store_true")
    parser.add_argument(
        "--time-core", choices=["ssm", "gru", "causal_conv"], default="ssm"
    )
    parser.add_argument(
        "--evidence-mode",
        choices=["dirichlet", "prob_average", "log_pool"],
        default="dirichlet",
    )
    parser.add_argument("--no-novelty", action="store_true")
    parser.add_argument("--deterministic-world", action="store_true")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    result = train_pien(
        PROJECT_ROOT,
        variant=args.variant,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        sadl_weight=args.sadl_weight,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        feature_set=args.feature_set,
        state_dim=args.state_dim,
        intent_dim=args.intent_dim,
        use_state_residual=not args.no_state_residual,
        use_stop=not args.no_stop,
        time_core=args.time_core,
        evidence_mode=args.evidence_mode,
        use_novelty=not args.no_novelty,
        use_heteroscedastic=not args.deterministic_world,
        output_tag=args.tag,
    )
    print(json.dumps(result, indent=2))
