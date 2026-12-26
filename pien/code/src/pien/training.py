from __future__ import annotations

import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from .model import PIEN, supply_demand_loss


ACTION_CONDITIONS = ["dark", "bright", "lowres"]
TEACHER_TEMPERATURE = 0.02


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def macro_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    prediction = probabilities.argmax(axis=1)
    one_hot = np.eye(probabilities.shape[1])[labels]
    nll = -np.log(
        np.clip(probabilities[np.arange(len(labels)), labels], 1e-8, 1.0)
    )
    brier = np.square(probabilities - one_hot).sum(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro")),
        "nll": float(nll.mean()),
        "brier": float(brier.mean()),
    }


def ece_score(labels: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = (prediction == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    score = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (
            (confidence >= low) & (confidence <= high)
            if high == 1.0
            else (confidence >= low) & (confidence < high)
        )
        if mask.any():
            score += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(score)


def load_factor_map(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["file_id"]: row for row in csv.DictReader(handle)}


def load_split_bank(
    feature_dir: Path, split: str, factor_map: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    data = np.load(feature_dir / f"{split}.npz", allow_pickle=True)
    if data["features"].ndim == 4 and tuple(data["features"].shape[1:3]) == (3, 5):
        return {
            "instance_ids": data["instance_ids"].astype(str).tolist(),
            "features": data["features"],
            "labels": data["labels"].astype(np.int64),
        }
    features_array = data["features"][:]
    keys_array = data["keys"][:]
    ids_array = data["instance_ids"][:]
    labels_array = data["labels"][:]
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, instance_id in enumerate(ids_array):
        grouped[str(instance_id)].append(index)
    instance_ids = sorted(grouped)
    features = []
    labels = []
    for instance_id in instance_ids:
        by_condition: dict[str, list[tuple[int, int]]] = {
            condition: [] for condition in ACTION_CONDITIONS
        }
        for index in grouped[instance_id]:
            factor = factor_map[str(keys_array[index])]
            condition = factor["condition"]
            if condition in by_condition:
                by_condition[condition].append(
                    (index, int(factor["condition_replicate"]))
                )
        if any(len(by_condition[c]) != 5 for c in ACTION_CONDITIONS):
            raise RuntimeError(f"{instance_id}: expected 5 views in every condition")
        ordered = []
        for condition in ACTION_CONDITIONS:
            ordered.extend(
                index
                for index, _ in sorted(by_condition[condition], key=lambda item: item[1])
            )
        features.append(features_array[ordered])
        labels.append(int(labels_array[grouped[instance_id][0]]))
    return {
        "instance_ids": instance_ids,
        "features": np.stack(features)
        .astype(np.float16)
        .reshape(len(instance_ids), 3, 5, features_array.shape[-1]),
        "labels": np.asarray(labels, dtype=np.int64),
    }


def build_oof_probe(
    train: dict[str, Any], output_path: Path, seed: int = 42
) -> dict[str, np.ndarray]:
    """Cross-fitted train-only linear evidence probe used for intent teachers."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = train["features"]
    labels = train["labels"]
    instance_count = len(labels)
    probabilities = np.zeros((instance_count, 15, 7), dtype=np.float32)
    folds = np.zeros(instance_count, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    feature_dim = features.shape[-1]
    for fold, (fit_idx, held_idx) in enumerate(
        splitter.split(np.zeros(instance_count), labels)
    ):
        folds[held_idx] = fold
        x_fit = torch.from_numpy(
            features[fit_idx].reshape(-1, feature_dim).astype(np.float32)
        ).to(device)
        y_fit = torch.from_numpy(
            np.repeat(labels[fit_idx], 15).astype(np.int64)
        ).to(device)
        mean = x_fit.mean(dim=0, keepdim=True)
        std = x_fit.std(dim=0, keepdim=True).clamp_min(1e-5)
        x_fit = (x_fit - mean) / std
        probe = torch.nn.Linear(feature_dim, 7).to(device)
        optimizer = torch.optim.AdamW(
            probe.parameters(), lr=0.05, weight_decay=1e-3
        )
        generator = torch.Generator().manual_seed(seed + fold)
        for _ in range(80):
            order = torch.randperm(len(x_fit), generator=generator).to(device)
            for start in range(0, len(order), 2048):
                batch = order[start : start + 2048]
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(probe(x_fit[batch]), y_fit[batch])
                loss.backward()
                optimizer.step()
        x_held = torch.from_numpy(
            features[held_idx].reshape(-1, feature_dim).astype(np.float32)
        ).to(device)
        held_probability = torch.softmax(
            probe((x_held - mean) / std), dim=1
        ).detach().cpu().numpy()
        probabilities[held_idx] = held_probability.reshape(len(held_idx), 15, 7)
        print(
            f"[pien-oof] fold={fold + 1}/5 fit={len(x_fit)} held={len(x_held)}",
            flush=True,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, probabilities=probabilities, folds=folds)
    return {"probabilities": probabilities, "folds": folds}


def teacher_scores(
    oof_views: torch.Tensor,
    current_probability: torch.Tensor,
    observation_count: int,
    cost: float = 0.005,
):
    """Label-free teacher: move toward cross-view consensus evidence."""
    grouped = oof_views.reshape(oof_views.shape[0], 3, 5, 7)
    goal_probability = grouped.mean(dim=(1, 2))
    current_distance = (current_probability - goal_probability).square().sum(dim=1)
    scores = []
    for action in range(3):
        updated = (
            current_probability[:, None, :] * observation_count
            + grouped[:, action]
        ) / (observation_count + 1)
        distance = (
            (updated - goal_probability[:, None, :]).square().sum(dim=-1).mean(1)
        )
        scores.append(current_distance - distance - cost)
    score = torch.stack(scores, dim=1)
    target = torch.softmax(score / TEACHER_TEMPERATURE, dim=1)
    return score, target


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()


def smoothed_nll(
    log_probability: torch.Tensor, labels: torch.Tensor, smoothing: float
) -> torch.Tensor:
    target = torch.full_like(log_probability, smoothing / log_probability.shape[1])
    target.scatter_add_(
        1,
        labels[:, None],
        torch.full_like(labels[:, None], 1.0 - smoothing, dtype=target.dtype),
    )
    return -(target * log_probability).sum(dim=1).mean()


def actor_objective(
    logits: torch.Tensor, target: torch.Tensor, hard_action: torch.Tensor
) -> torch.Tensor:
    return 0.5 * soft_cross_entropy(logits, target) + 0.5 * F.cross_entropy(
        logits, hard_action
    )


def world_nll(
    model: PIEN,
    state: torch.Tensor,
    all_view_features: torch.Tensor,
):
    mean, logvar, _ = model.world_distribution(state)
    with torch.no_grad():
        projected = model.observation_latent(
            model.feature_proj(
                all_view_features.reshape(-1, model.feature_dim).float()
            )
        ).reshape(state.shape[0], 3, 5, model.state_dim)
    residual = (projected - mean.unsqueeze(2)).square() * torch.exp(-logvar).unsqueeze(2)
    nll = 0.5 * (logvar.unsqueeze(2) + residual)
    nll = nll.mean()
    # A retrieval term makes the predicted action effects identifiable beyond
    # heteroscedastic regression.
    target_mean = F.normalize(projected.mean(dim=2), dim=-1)
    predicted = F.normalize(mean, dim=-1)
    flat_predicted = predicted.reshape(-1, model.state_dim)
    flat_target = target_mean.reshape(-1, model.state_dim)
    logits = flat_predicted @ flat_target.T / 0.1
    labels = torch.arange(flat_predicted.shape[0], device=state.device)
    retrieval = F.cross_entropy(logits, labels)
    return nll + 0.2 * retrieval, {
        "world_nll": float(nll.detach()),
        "world_retrieval": float(retrieval.detach()),
    }


def sample_unused_view(
    used: torch.Tensor,
    actions: torch.Tensor,
    rng: np.random.Generator,
) -> torch.Tensor:
    replicates = np.empty(actions.shape[0], dtype=np.int64)
    used_np = used.cpu().numpy()
    action_np = actions.cpu().numpy()
    for item in range(actions.shape[0]):
        choices = [
            replicate
            for replicate in range(5)
            if not used_np[item, action_np[item], replicate]
        ]
        if not choices:
            choices = list(range(5))
        replicate = choices[int(rng.integers(len(choices)))]
        replicates[item] = replicate
        used_np[item, action_np[item], replicate] = True
    used.copy_(torch.from_numpy(used_np).to(used.device))
    return torch.from_numpy(replicates).to(actions.device)


def train_pien(
    project_root: Path,
    variant: str,
    seed: int,
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 8e-4,
    sadl_weight: float = 0.01,
    dropout: float = 0.1,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
    feature_set: str = "imagenet",
    state_dim: int = 192,
    intent_dim: int = 16,
    use_state_residual: bool = True,
    use_stop: bool = True,
    time_core: str = "ssm",
    evidence_mode: str = "dirichlet",
    use_novelty: bool = True,
    use_heteroscedastic: bool = True,
    output_tag: str | None = None,
) -> dict[str, Any]:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_names = {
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
    }
    if feature_set not in feature_names:
        raise ValueError(feature_set)
    feature_dir = project_root / "data/features" / feature_names[feature_set]
    factor_map = load_factor_map(project_root / "data/manifests/factor_manifest.csv")
    train = load_split_bank(feature_dir, "train", factor_map)
    val = load_split_bank(feature_dir, "val", factor_map)
    oof_path = (
        project_root
        / "results/pien"
        / (
            "oof_probe.npz"
            if feature_set == "imagenet"
            else f"oof_probe_{feature_set}.npz"
        )
    )
    if oof_path.exists():
        archive = np.load(oof_path)
        oof = archive["probabilities"]
    else:
        oof = build_oof_probe(train, oof_path)["probabilities"]

    train_features = torch.from_numpy(train["features"]).to(device)
    train_labels = torch.from_numpy(train["labels"]).to(device)
    oof_tensor = torch.from_numpy(oof).to(device)
    mean_goal_features = (
        train_features.float().mean(dim=(1, 2)).to(torch.float16)
    )

    model = PIEN(
        variant=variant,
        dropout=dropout,
        state_dim=state_dim,
        intent_dim=intent_dim,
        use_state_residual=use_state_residual,
        use_stop=use_stop,
        time_core=time_core,
        evidence_mode=evidence_mode,
        use_novelty=use_novelty,
        use_heteroscedastic=use_heteroscedastic,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=learning_rate * 0.05
    )
    tag = output_tag or f"{variant}_seed{seed}"
    run_dir = project_root / "results/pien" / tag
    checkpoint_dir = project_root / "checkpoints/pien" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_epoch = 0
    start_time = time.time()
    rng = np.random.default_rng(seed + 9001)
    history = []

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train_labels))
        totals: dict[str, float] = defaultdict(float)
        batches = 0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            index_tensor = torch.from_numpy(indices.astype(np.int64)).to(device)
            batch = len(indices)
            labels = train_labels[index_tensor]
            all_features = train_features[index_tensor]
            instance_oof = oof_tensor[index_tensor]
            state, alpha = model.initial_state(batch, device)
            observation_count = torch.zeros(batch, device=device, dtype=torch.long)
            previous_action = torch.full(
                (batch,), 3, device=device, dtype=torch.long
            )
            used = torch.zeros(
                batch, 3, 5, device=device, dtype=torch.bool
            )

            first_action = torch.from_numpy(rng.integers(0, 3, size=batch)).to(device)
            first_replicate = torch.from_numpy(rng.integers(0, 5, size=batch)).to(device)
            first_feature = torch.stack(
                [
                    all_features[item, int(first_action[item]), int(first_replicate[item])]
                    for item in range(batch)
                ]
            )
            for item in range(batch):
                used[item, int(first_action[item]), int(first_replicate[item])] = True
            state, alpha = model.observe(
                state, alpha, observation_count, first_feature
            )
            current_feature = first_feature
            observation_count += 1
            current_oof = torch.stack(
                [
                    instance_oof[item].reshape(15, 7)[
                        int(first_action[item]) * 5 + int(first_replicate[item])
                    ]
                    for item in range(batch)
                ]
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            terms: dict[str, float] = defaultdict(float)

            # At most five total observations: one start plus four decisions.
            for step in range(5):
                probability, risk_logit = model.readout(state, alpha)
                classification = smoothed_nll(
                    torch.log(probability.clamp_min(1e-8)),
                    labels,
                    label_smoothing,
                )
                risk_target = 1.0 - current_oof.gather(1, labels[:, None]).squeeze(1)
                risk_loss = F.binary_cross_entropy_with_logits(
                    risk_logit, risk_target
                )
                step_loss = classification + 0.2 * risk_loss
                terms["classification"] += float(classification.detach())
                terms["risk"] += float(risk_loss.detach())
                if sadl_weight > 0 and variant in {
                    "pien",
                    "transformer_matched",
                    "transformer_flop_matched",
                } and step == 0:
                    sadl_loss = supply_demand_loss(
                        model.feature_proj(current_feature.float()), state
                    )
                    step_loss = step_loss + sadl_weight * sadl_loss
                    terms["sadl"] += float(sadl_loss.detach())

                if step == 4:
                    total_loss = total_loss + step_loss / 5.0
                    break

                score_target, policy_target = teacher_scores(
                    instance_oof,
                    current_oof,
                    observation_count=step + 1,
                )
                teacher_action = score_target.argmax(dim=1)

                if variant == "direct_q":
                    action_logits = model.direct_action_logits(state)
                    utility_loss = F.smooth_l1_loss(
                        action_logits * 25.0, score_target * 25.0
                    )
                    step_loss = step_loss + utility_loss
                    terms["utility"] += float(utility_loss.detach())
                else:
                    world_loss, world_terms = world_nll(
                        model, state, all_features
                    )
                    step_loss = step_loss + world_loss
                    terms["world"] += float(world_loss.detach())
                    terms["world_nll"] += world_terms["world_nll"]
                    terms["world_retrieval"] += world_terms["world_retrieval"]
                    if variant == "w_greedy":
                        _, _, action_states = model.world_distribution(state)
                        utility = model.world_utility(
                            torch.stack(action_states, dim=1)
                        ).squeeze(-1)
                        utility_loss = F.smooth_l1_loss(
                            utility * 25.0, score_target * 25.0
                        )
                        step_loss = step_loss + utility_loss
                        terms["utility"] += float(utility_loss.detach())

                if variant in {
                    "pien",
                    "transformer_matched",
                    "transformer_flop_matched",
                }:
                    e_current, deficit = model.encode_intent_evidence(
                        state, alpha, risk_logit
                    )
                    if model.use_stop:
                        stop_target = (
                            score_target.max(dim=1).values <= 0.0
                        ).float()
                        stop_loss = F.binary_cross_entropy(
                            model.stop_probability(deficit), stop_target
                        )
                    else:
                        stop_loss = torch.zeros((), device=device)
                    generated_intent = model.generate_goal_intent(
                        e_current, deficit
                    )
                    generated_logits = model.actor_logits(
                        e_current,
                        generated_intent,
                        deficit,
                        previous_action,
                    )

                next_replicate = sample_unused_view(
                    used, teacher_action, rng
                )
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
                next_state, next_alpha = model.observe(
                    state, alpha, observation_count, next_feature
                )

                if variant in {
                    "pien",
                    "transformer_matched",
                    "transformer_flop_matched",
                }:
                    next_probability, next_risk_logit = model.readout(
                        next_state, next_alpha
                    )
                    e_after, _ = model.encode_intent_evidence(
                        next_state, next_alpha, next_risk_logit
                    )
                    local_intent = e_after - e_current
                    goal_target = model.goal_state(mean_goal_features[index_tensor])
                    goal_intent = goal_target.detach() - e_current
                    local_logits = model.actor_logits(
                        e_current, local_intent, deficit, previous_action
                    )
                    goal_logits = model.actor_logits(
                        e_current, goal_intent, deficit, previous_action
                    )
                    predicted_effects = model.world_intent_effect(state)
                    # A single sampled geometry draw acts as stochastic
                    # regularisation; averaging all five replicas was tested
                    # and worsened both validation F1 and AU-FER.
                    probe_replicates = torch.from_numpy(
                        rng.integers(0, 5, size=batch * 3)
                    ).to(device)
                    probe_feature_list = []
                    for item in range(batch):
                        for action in range(3):
                            flat = item * 3 + action
                            probe_feature_list.append(
                                all_features[
                                    item,
                                    action,
                                    int(probe_replicates[flat]),
                                ]
                            )
                    probe_features = torch.stack(probe_feature_list)
                    repeated_state = state.repeat_interleave(3, dim=0)
                    repeated_alpha = alpha.repeat_interleave(3, dim=0)
                    repeated_count = observation_count.repeat_interleave(3)
                    if model.is_transformer_matched:
                        original_memory = model._memory
                        model._memory = [
                            token.repeat_interleave(3, dim=0)
                            for token in original_memory
                        ]
                        probe_state, probe_alpha = model.observe(
                            repeated_state,
                            repeated_alpha,
                            repeated_count,
                            probe_features,
                        )
                        model._memory = original_memory
                    elif model.time_core == "causal_conv":
                        original_memory = model._conv_memory
                        model._conv_memory = [
                            token.repeat_interleave(3, dim=0)
                            for token in original_memory
                        ]
                        probe_state, probe_alpha = model.observe(
                            repeated_state,
                            repeated_alpha,
                            repeated_count,
                            probe_features,
                        )
                        model._conv_memory = original_memory
                    else:
                        probe_state, probe_alpha = model.observe(
                            repeated_state,
                            repeated_alpha,
                            repeated_count,
                            probe_features,
                        )
                    _, probe_risk = model.readout(probe_state, probe_alpha)
                    probe_e, _ = model.encode_intent_evidence(
                        probe_state, probe_alpha, probe_risk
                    )
                    target_effects = (
                        probe_e.reshape(batch, 3, model.intent_dim)
                        - e_current.unsqueeze(1)
                    ).detach()
                    effect_regression = F.mse_loss(
                        predicted_effects, target_effects
                    )
                    effect_retrieval = F.cross_entropy(
                        F.normalize(
                            predicted_effects.reshape(
                                batch * 3, model.intent_dim
                            ),
                            dim=-1,
                        )
                        @ F.normalize(
                            target_effects.reshape(
                                batch * 3, model.intent_dim
                            ),
                            dim=-1,
                        ).T
                        / 0.1,
                        torch.arange(
                            batch * 3, device=device, dtype=torch.long
                        ),
                    )
                    effect_policy_logits = model.effect_compatibility_logits(
                        generated_intent, predicted_effects
                    )
                    effect_policy_loss = actor_objective(
                        effect_policy_logits, policy_target, teacher_action
                    )
                    actor_loss = (
                        actor_objective(
                            local_logits, policy_target, teacher_action
                        )
                        + actor_objective(
                            goal_logits, policy_target, teacher_action
                        )
                    ) / 2.0
                    predicted_actor_loss = actor_objective(
                        generated_logits, policy_target, teacher_action
                    )
                    # The actor sees a detached endpoint, while the generator
                    # trains the shared goal encoder through the endpoint path.
                    generator_loss = F.mse_loss(
                        generated_intent, goal_target - e_current
                    )
                    step_loss = (
                        step_loss
                        + 2.0 * actor_loss
                        + 0.5 * predicted_actor_loss
                        + 0.2 * generator_loss
                        + effect_regression
                        + 0.2 * effect_retrieval
                        + effect_policy_loss
                        + 0.3 * stop_loss
                    )
                    terms["actor"] += float(actor_loss.detach())
                    terms["predicted_actor"] += float(predicted_actor_loss.detach())
                    terms["intent_generator"] += float(generator_loss.detach())
                    terms["effect_regression"] += float(
                        effect_regression.detach()
                    )
                    terms["effect_retrieval"] += float(
                        effect_retrieval.detach()
                    )
                    terms["effect_policy"] += float(effect_policy_loss.detach())
                    terms["stop"] += float(stop_loss.detach())
                    state, alpha = next_state, next_alpha
                elif variant == "w_greedy":
                    state, alpha = next_state, next_alpha
                else:
                    state, alpha = next_state, next_alpha

                current_oof = (
                    current_oof * (step + 1) + next_oof
                ) / (step + 2)
                observation_count += 1
                previous_action = teacher_action
                current_feature = next_feature
                total_loss = total_loss + step_loss / 5.0

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batches += 1
            for key, value in terms.items():
                totals[key] += value / 5.0

        scheduler.step()
        validation = evaluate_pien(
            model,
            val,
            device,
            seeds=[0],
            start_conditions=[0, 1, 2],
            budgets=[1, 2, 3, 4, 5],
        )
        record = {
            "epoch": epoch + 1,
            "losses": {key: value / max(1, batches) for key, value in totals.items()},
            "validation": validation,
            "elapsed": time.time() - start_time,
        }
        history.append(record)
        print(
            f"[{tag}] epoch={epoch + 1}/{epochs} "
            f"B1={validation['metrics']['1']['macro_f1']:.4f} "
            f"B3={validation['metrics']['3']['macro_f1']:.4f} "
            f"B5={validation['metrics']['5']['macro_f1']:.4f} "
            f"ECE3={validation['metrics']['3']['ece']:.4f}",
            flush=True,
        )
        selection_score = validation["metrics"]["3"]["macro_f1"]
        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch + 1
            torch.save(
                {
                    "model": model.state_dict(),
                    "variant": variant,
                    "seed": seed,
                    "epoch": epoch + 1,
                    "validation": validation,
                    "state_dim": state_dim,
                    "intent_dim": intent_dim,
                    "use_state_residual": use_state_residual,
                    "use_stop": use_stop,
                    "time_core": time_core,
                    "evidence_mode": evidence_mode,
                    "use_novelty": use_novelty,
                    "use_heteroscedastic": use_heteroscedastic,
                },
                checkpoint_dir / "best.pt",
            )
            (run_dir / "best_validation.json").write_text(
                json.dumps(validation, indent=2), encoding="utf-8"
            )

    summary = {
        "variant": variant,
        "seed": seed,
        "parameters": model.trainable_parameters(),
        "best_epoch": best_epoch,
        "best_validation_macro_f1_at_3": best_score,
        "elapsed_seconds": time.time() - start_time,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "sadl_weight": sadl_weight,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "feature_set": feature_set,
        "state_dim": state_dim,
        "intent_dim": intent_dim,
        "use_state_residual": use_state_residual,
        "use_stop": use_stop,
        "time_core": time_core,
        "evidence_mode": evidence_mode,
        "use_novelty": use_novelty,
        "use_heteroscedastic": use_heteroscedastic,
        "history": history,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


@torch.no_grad()
def evaluate_pien(
    model: PIEN,
    bank: dict[str, Any],
    device: torch.device,
    seeds: list[int],
    start_conditions: list[int],
    budgets: list[int],
    intent_mode: str = "normal",
    include_arrays: bool = False,
    use_stop_head: bool = True,
    stop_threshold: float = 0.5,
    action_policy: str = "model",
) -> dict[str, Any]:
    if action_policy not in {"model", "cyclic", "random_fixed"}:
        raise ValueError(f"Unknown action_policy: {action_policy}")
    model.eval()
    features = torch.from_numpy(bank["features"]).to(device)
    labels = bank["labels"]
    instance_count = len(labels)
    probabilities = {
        budget: np.zeros((instance_count, 7), dtype=np.float64) for budget in budgets
    }
    action_counts: Counter[int] = Counter()
    starts = [(seed, start) for seed in seeds for start in start_conditions]
    for seed, start_condition in starts:
        for instance in range(instance_count):
            local_rng = np.random.default_rng(
                seed * 1_000_003
                + start_condition * 10_007
                + sum(map(ord, bank["instance_ids"][instance]))
            )
            state, alpha = model.initial_state(1, device)
            observation_count = torch.zeros(1, device=device, dtype=torch.long)
            previous_action = torch.tensor([3], device=device, dtype=torch.long)
            used = torch.zeros(1, 3, 5, device=device, dtype=torch.bool)
            replicate = int(local_rng.integers(0, 5))
            used[0, start_condition, replicate] = True
            feature = features[instance, start_condition, replicate].unsqueeze(0)
            state, alpha = model.observe(
                state, alpha, observation_count, feature
            )
            observation_count += 1
            stopped = False
            last_probability = None
            for budget in range(1, max(budgets) + 1):
                probability, risk_logit = model.readout(state, alpha)
                last_probability = probability[0].cpu().numpy()
                if budget in probabilities:
                    probabilities[budget][instance] += (
                        probability[0].cpu().numpy() / len(starts)
                    )
                if budget == max(budgets):
                    break
                if action_policy == "model":
                    if model.variant in {
                        "pien",
                        "transformer_matched",
                        "transformer_flop_matched",
                    }:
                        e_current, deficit = model.encode_intent_evidence(
                            state, alpha, risk_logit
                        )
                        intent = model.generate_goal_intent(e_current, deficit)
                        if intent_mode == "zero":
                            intent = torch.zeros_like(intent)
                        elif intent_mode == "opposite":
                            intent = -intent
                        elif intent_mode == "random":
                            random_direction = torch.randn_like(intent)
                            random_direction = F.normalize(
                                random_direction, dim=1
                            ) * intent.norm(dim=1, keepdim=True).clamp_min(1e-4)
                            intent = random_direction
                        logits = model.effect_compatibility_logits(
                            intent, model.world_intent_effect(state)
                        )
                        if (
                            use_stop_head
                            and model.use_stop
                            and float(model.stop_probability(deficit)[0].item())
                            >= stop_threshold
                        ):
                            # Carry the frozen belief through all larger budgets.
                            for future_budget in range(
                                budget + 1, max(budgets) + 1
                            ):
                                if future_budget in probabilities:
                                    probabilities[future_budget][instance] += (
                                        last_probability / len(starts)
                                    )
                            stopped = True
                    elif model.variant == "w_greedy":
                        logits = model.direct_action_logits(state)
                    else:
                        logits = model.direct_action_logits(state)
                    if stopped:
                        break
                    action = int(logits.argmax(dim=1)[0].item())
                elif action_policy == "cyclic":
                    action = int((start_condition + budget) % 3)
                else:
                    action = int(local_rng.integers(0, 3))
                action_counts[action] += 1
                available = [
                    rep for rep in range(5) if not used[0, action, rep]
                ]
                if not available:
                    action = (action + 1) % 3
                    available = [
                        rep for rep in range(5) if not used[0, action, rep]
                    ]
                replicate = available[int(local_rng.integers(len(available)))]
                used[0, action, replicate] = True
                feature = features[instance, action, replicate].unsqueeze(0)
                state, alpha = model.observe(
                    state, alpha, observation_count, feature
                )
                observation_count += 1
                previous_action = torch.tensor([action], device=device)
    metrics = {}
    for budget in budgets:
        result = macro_metrics(labels, probabilities[budget].astype(np.float32))
        result["ece"] = ece_score(
            labels, probabilities[budget].astype(np.float32)
        )
        metrics[str(budget)] = result
    ordered_budgets = sorted(budgets)
    bm_f1 = float(
        np.mean([metrics[str(budget)]["macro_f1"] for budget in ordered_budgets])
    )
    au_fer = float(
        np.trapezoid(
            [metrics[str(b)]["macro_f1"] for b in ordered_budgets],
            x=np.asarray(ordered_budgets, dtype=np.float64),
        )
        / (max(budgets) - min(budgets))
    )
    output = {
        "metrics": metrics,
        "bm_f1": bm_f1,
        "au_fer": au_fer,
        "action_counts": dict(sorted(action_counts.items())),
        "intent_mode": intent_mode,
        "action_policy": action_policy,
        "instances": instance_count,
    }
    if include_arrays:
        output["probabilities"] = {
            str(budget): probabilities[budget].astype(np.float32)
            for budget in budgets
        }
    return output
