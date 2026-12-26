#!/usr/bin/env python3
import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists() or (p / "data/features/convnext_tiny_affectnet/train.npz").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.model import PIEN
from pien.training import (
    evaluate_pien,
    load_factor_map,
    load_split_bank,
    sample_unused_view,
    teacher_scores,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-tag", required=True)
    parser.add_argument("--output-tag", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda")
    source = PROJECT_ROOT / "checkpoints/pien" / args.source_tag / "best.pt"
    state = torch.load(source, map_location="cpu", weights_only=False)
    model = PIEN(variant="pien").to(device)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    print("missing_keys", missing, "unexpected_keys", unexpected)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.stop_head.parameters():
        parameter.requires_grad_(True)

    factor_map = load_factor_map(PROJECT_ROOT / "data/manifests/factor_manifest.csv")
    feature_dir = PROJECT_ROOT / "data/features/convnext_tiny_affectnet"
    train = load_split_bank(feature_dir, "train", factor_map)
    val = load_split_bank(feature_dir, "val", factor_map)
    oof = np.load(PROJECT_ROOT / "results/pien/oof_probe_affectnet.npz")[
        "probabilities"
    ]
    features = torch.from_numpy(train["features"]).to(device)
    oof_tensor = torch.from_numpy(oof).to(device)
    optimizer = torch.optim.AdamW(model.stop_head.parameters(), lr=1e-3)
    rng = np.random.default_rng(state.get("seed", 0) + 4411)
    output_dir = PROJECT_ROOT / "checkpoints/pien" / args.output_tag
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dir = PROJECT_ROOT / "results/pien" / args.output_tag
    result_dir.mkdir(parents=True, exist_ok=True)
    best_au = -1.0
    history = []

    for epoch in range(args.epochs):
        order = rng.permutation(len(train["labels"]))
        losses = []
        positives = 0
        examples = 0
        for start in range(0, len(order), args.batch_size):
            indices = order[start : start + args.batch_size]
            index_tensor = torch.from_numpy(indices.astype(np.int64)).to(device)
            batch = len(indices)
            all_features = features[index_tensor]
            instance_oof = oof_tensor[index_tensor]
            with torch.no_grad():
                state_tensor, alpha = model.initial_state(batch, device)
                count = torch.zeros(batch, device=device, dtype=torch.long)
                used = torch.zeros(batch, 3, 5, device=device, dtype=torch.bool)
                first_action = torch.from_numpy(rng.integers(0, 3, size=batch)).to(
                    device
                )
                first_replicate = torch.from_numpy(rng.integers(0, 5, size=batch)).to(
                    device
                )
                first_feature = torch.stack(
                    [
                        all_features[item, int(first_action[item]), int(first_replicate[item])]
                        for item in range(batch)
                    ]
                )
                for item in range(batch):
                    used[item, int(first_action[item]), int(first_replicate[item])] = True
                state_tensor, alpha = model.observe(
                    state_tensor, alpha, count, first_feature
                )
                count += 1
                current_oof = torch.stack(
                    [
                        instance_oof[item].reshape(15, 7)[
                            int(first_action[item]) * 5 + int(first_replicate[item])
                        ]
                        for item in range(batch)
                    ]
                )
            optimizer.zero_grad(set_to_none=True)
            batch_loss = torch.zeros((), device=device)
            for step in range(4):
                score_target, _ = teacher_scores(
                    instance_oof, current_oof, observation_count=step + 1
                )
                with torch.no_grad():
                    _, risk_logit = model.readout(state_tensor, alpha)
                    deficit = model.deficit(alpha, risk_logit)
                target = (score_target.max(dim=1).values <= -0.02).float()
                logits = model.stop_head(deficit).squeeze(-1)
                batch_loss = batch_loss + F.binary_cross_entropy_with_logits(
                    logits, target
                ) / 4.0
                positives += int(target.sum().item())
                examples += batch
                teacher_action = score_target.argmax(dim=1)
                next_replicate = sample_unused_view(used, teacher_action, rng)
                next_feature = torch.stack(
                    [
                        all_features[
                            item,
                            int(teacher_action[item]),
                            int(next_replicate[item]),
                        ]
                        for item in range(batch)
                    ]
                )
                next_oof = torch.stack(
                    [
                        instance_oof[item].reshape(15, 7)[
                            int(teacher_action[item]) * 5
                            + int(next_replicate[item])
                        ]
                        for item in range(batch)
                    ]
                )
                with torch.no_grad():
                    state_tensor, alpha = model.observe(
                        state_tensor, alpha, count, next_feature
                    )
                count += 1
                current_oof = (
                    current_oof * (step + 1) + next_oof
                ) / (step + 2)
            batch_loss.backward()
            optimizer.step()
            losses.append(float(batch_loss.detach()))

        validation = evaluate_pien(
            model,
            val,
            device,
            seeds=[0],
            start_conditions=[0, 1, 2],
            budgets=[1, 2, 3, 4, 5],
            intent_mode="normal",
        )
        record = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "stop_positive_rate": positives / max(1, examples),
            "validation": validation,
        }
        history.append(record)
        print(
            f"[stop-head] epoch={epoch+1}/{args.epochs} "
            f"loss={record['loss']:.4f} rate={record['stop_positive_rate']:.3f} "
            f"B3={validation['metrics']['3']['macro_f1']:.4f} "
            f"AU={validation['au_fer']:.4f}",
            flush=True,
        )
        if validation["au_fer"] > best_au:
            best_au = validation["au_fer"]
            torch.save(
                {
                    "model": copy.deepcopy(model.state_dict()),
                    "variant": "pien",
                    "seed": state.get("seed", 0),
                    "epoch": state["epoch"],
                    "stop_head_epoch": epoch + 1,
                    "validation": validation,
                    "source_tag": args.source_tag,
                },
                output_dir / "best.pt",
            )
            (result_dir / "best_validation.json").write_text(
                json.dumps(validation, indent=2), encoding="utf-8"
            )
    (result_dir / "summary.json").write_text(
        json.dumps(
            {
                "source_tag": args.source_tag,
                "best_validation_au_fer": best_au,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
