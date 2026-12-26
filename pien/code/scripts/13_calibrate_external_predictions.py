#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

_HERE = Path(__file__).resolve()
CODE_ROOT = _HERE.parents[1]
PROJECT_ROOT = next(
    p
    for p in (_HERE.parents[2], _HERE.parents[1])
    if (p / "data/manifests/manifest_all.csv").exists() or (p / "data/features/affectnet_active/test.npz").exists()
)
sys.path.insert(0, str(CODE_ROOT / "src"))

from pien.training import ece_score, macro_metrics


def calibrate_temperature(validation_probability, validation_label, test_probability):
    log_validation = np.log(np.clip(validation_probability, 1e-8, 1.0))
    best = None
    for temperature in np.linspace(0.2, 5.0, 97):
        candidate = np.exp(log_validation / temperature)
        candidate /= candidate.sum(axis=1, keepdims=True)
        nll = -np.log(
            np.clip(
                candidate[np.arange(len(validation_label)), validation_label],
                1e-8,
                1.0,
            )
        ).mean()
        if best is None or nll < best[0]:
            best = (float(nll), float(temperature))
    temperature = best[1]
    log_test = np.log(np.clip(test_probability, 1e-8, 1.0))
    calibrated = np.exp(log_test / temperature)
    calibrated /= calibrated.sum(axis=1, keepdims=True)
    return temperature, calibrated


def calibrate_vector_scaling(validation_probability, validation_label, test_probability):
    log_validation = torch.log(
        torch.tensor(validation_probability, dtype=torch.float32).clamp_min(1e-8)
    )
    label = torch.tensor(validation_label, dtype=torch.long)
    classes = validation_probability.shape[1]
    slope = torch.ones(classes, requires_grad=True)
    bias = torch.zeros(classes, requires_grad=True)
    optimizer = torch.optim.Adam([slope, bias], lr=0.03)
    for _ in range(150):
        optimizer.zero_grad()
        loss = F.nll_loss(log_validation * slope + bias, label)
        regularizer = 0.01 * ((slope - 1.0).square().mean() + bias.square().mean())
        (loss + regularizer).backward()
        optimizer.step()
        with torch.no_grad():
            slope.clamp_(0.2, 5.0)
            bias.clamp_(-5.0, 5.0)
    with torch.no_grad():
        log_test = torch.log(
            torch.tensor(test_probability, dtype=torch.float32).clamp_min(1e-8)
        )
        calibrated = torch.softmax(log_test * slope + bias, dim=1).numpy()
    return (
        slope.detach().numpy().tolist(),
        bias.detach().numpy().tolist(),
        calibrated,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    base = PROJECT_ROOT / "results/pien/external_active"
    validation = np.load(base / f"{args.tag}_val_normal_predictions.npz")
    test = np.load(base / f"{args.tag}_test_normal_predictions.npz")
    validation_label = validation["labels"]
    test_label = test["labels"]
    output = {"tag": args.tag, "budgets": {}}
    for budget in range(1, 6):
        validation_probability = validation[f"probabilities_b{budget}"]
        test_probability = test[f"probabilities_b{budget}"]
        temperature, temperature_probability = calibrate_temperature(
            validation_probability, validation_label, test_probability
        )
        slope, bias, vector_probability = calibrate_vector_scaling(
            validation_probability, validation_label, test_probability
        )
        output["budgets"][str(budget)] = {
            "raw": {
                **macro_metrics(test_label, test_probability),
                "ece": ece_score(test_label, test_probability),
            },
            "temperature": {
                "temperature": temperature,
                **macro_metrics(test_label, temperature_probability),
                "ece": ece_score(test_label, temperature_probability),
            },
            "vector_scaling": {
                "slope": slope,
                "bias": bias,
                **macro_metrics(test_label, vector_probability),
                "ece": ece_score(test_label, vector_probability),
            },
        }
    output_path = base / f"{args.tag}_calibration.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
