#!/usr/bin/env python3
"""Structural smoke test for the PIEN v1.0 release."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "src"))

from pien.model import PIEN


def main() -> None:
    manifest = ROOT / "data" / "manifests" / "factor_manifest.csv"
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 25660, len(rows)
    assert len({row["source_group_id"] for row in rows}) == 1283
    assert {row["condition"] for row in rows} == {
        "dark",
        "bright",
        "lowres",
        "standard",
    }

    checkpoints = sorted((ROOT / "checkpoints" / "pien").glob("*/best.pt"))
    assert len(checkpoints) == 5, len(checkpoints)
    for checkpoint_path in checkpoints:
        state = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        model = PIEN(
            variant=state["variant"],
            state_dim=state.get("state_dim", 192),
            intent_dim=state.get("intent_dim", 16),
            use_state_residual=state.get("use_state_residual", False),
            use_stop=state.get("use_stop", False),
            time_core=state.get("time_core", "ssm"),
            evidence_mode=state.get("evidence_mode", "dirichlet"),
            use_novelty=state.get("use_novelty", True),
            use_heteroscedastic=state.get("use_heteroscedastic", True),
        )
        load = model.load_state_dict(state["model"], strict=False)
        assert not load.missing_keys, load.missing_keys
        assert not load.unexpected_keys, load.unexpected_keys
        assert sum(p.numel() for p in model.parameters()) == 815526

    profile = json.loads(
        (
            ROOT / "results" / "pien" / "end_to_end_profile.json"
        ).read_text(encoding="utf-8")
    )
    for model_name in (
        "pien",
        "transformer_matched",
        "transformer_flop_matched",
    ):
        batch16 = profile[model_name]["batch_16"]["full_pipeline"]
        assert 400.0 < batch16["episodes_per_second"] < 450.0
        assert 37.0 < batch16["mean_ms"] < 39.0

    print("PIEN v1.0 release smoke test: ALL PASS")


if __name__ == "__main__":
    main()
