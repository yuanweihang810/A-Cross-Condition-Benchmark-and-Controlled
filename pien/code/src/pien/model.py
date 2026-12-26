from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, output_dim),
    )


def evidence_summary(alpha: torch.Tensor) -> torch.Tensor:
    probability = alpha / alpha.sum(dim=1, keepdim=True)
    entropy = -(probability * torch.log(probability.clamp_min(1e-8))).sum(
        dim=1, keepdim=True
    )
    top_two = probability.topk(2, dim=1).values
    margin = (top_two[:, 0] - top_two[:, 1]).unsqueeze(1)
    confidence = top_two[:, :1]
    precision = torch.log(alpha.sum(dim=1, keepdim=True) + 1e-6)
    return torch.cat([probability, entropy, margin, confidence, precision], dim=1)


def supply_demand_loss(
    source: torch.Tensor,
    endpoint: torch.Tensor,
    snr: float = 10.0,
    ridge: float = 1e-3,
) -> torch.Tensor:
    """A compact SADL-style supply/demand capacity constraint.

    It is intentionally a PIEN adaptation rather than a claim of bit-exact
    reproduction of the full released SADL implementation.
    """

    def gram_basis(matrix: torch.Tensor):
        centered = matrix.float() - matrix.float().mean(dim=0, keepdim=True)
        centered = torch.nan_to_num(centered, nan=0.0, posinf=0.0, neginf=0.0)
        # Work in sample space (N x N) rather than feature space (D x D).
        # For D=192 and N=64 this avoids many repeated zero eigenvalues and is
        # numerically much better conditioned on CUDA.
        gram = centered @ centered.T / max(1, matrix.shape[0] - 1)
        gram = 0.5 * (gram + gram.T) + 1e-4 * torch.eye(
            gram.shape[0], device=gram.device, dtype=gram.dtype
        )
        eigenvalues, eigenvectors = torch.linalg.eigh(gram)
        eigenvalues = eigenvalues.clamp_min(0.0)
        capacity = torch.log1p(snr * eigenvalues).mean() / math.log1p(snr)
        keep = eigenvalues > 1e-8
        basis = eigenvectors[:, keep]
        if basis.shape[1] == 0:
            basis = eigenvectors[:, :1]
        return basis, capacity

    def transmission(source_matrix: torch.Tensor, target_matrix: torch.Tensor):
        left_h, _ = gram_basis(source_matrix)
        left_z, _ = gram_basis(target_matrix)
        # Canonical correlations are singular values between orthonormal row-space
        # bases, never requiring a D x D matrix inverse.
        correlations = torch.linalg.svdvals(left_h.T @ left_z).clamp(0.0, 0.999)
        return torch.log1p(snr * correlations.square()).mean() / math.log1p(snr)

    _, demand = gram_basis(endpoint)
    demand = demand.detach()
    _, source_capacity = gram_basis(source)
    supply = torch.minimum(
        source_capacity, transmission(source, endpoint)
    )
    # The factor 10 makes the normalized capacity gap numerically comparable
    # to ordinary cross-entropy terms.
    return 10.0 * F.relu(
        torch.log(demand + 1e-4) - torch.log(supply + 1e-4)
    ).square()


class CompactSelfAttentionBlock(nn.Module):
    """Standard multi-head self-attention with a 128-d internal projection.

    The internal width is chosen to match the PIEN gated state-space temporal
    module's parameter and compute budget while preserving a genuinely
    standard Q/K/V softmax-attention computation.
    """

    def __init__(
        self,
        d_model: int,
        inner_dim: int = 128,
        n_heads: int = 4,
        ffn_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        if inner_dim % n_heads:
            raise ValueError("inner_dim must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = inner_dim // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, inner_dim * 3)
        self.output = nn.Linear(inner_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(
            batch, length, 3, self.n_heads, self.head_dim
        )
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        attention = torch.softmax(
            query @ key.transpose(-2, -1) / math.sqrt(self.head_dim), dim=-1
        )
        attended = self.dropout(attention) @ value
        attended = attended.transpose(1, 2).reshape(batch, length, -1)
        x = x + self.dropout(self.output(attended))
        x = x + self.ffn(self.norm2(x))
        return x


class PIEN(nn.Module):
    """Predictive Intent-to-Evidence Network.

    The main variant contains no self-attention.  The visual features come from
    a pure-convolution ConvNeXt trunk; temporal evidence accumulation is a
    gated diagonal state-space recurrence; the inverse controller sees intent
    displacement rather than a standalone state vector.
    """

    def __init__(
        self,
        variant: str = "pien",
        feature_dim: int = 768,
        state_dim: int = 192,
        intent_dim: int = 16,
        action_dim: int = 8,
        num_classes: int = 7,
        num_actions: int = 3,
        dropout: float = 0.1,
        use_state_residual: bool = True,
        use_stop: bool = True,
        time_core: str = "ssm",
        evidence_mode: str = "dirichlet",
        use_novelty: bool = True,
        use_heteroscedastic: bool = True,
    ):
        super().__init__()
        if variant not in {
            "pien",
            "direct_q",
            "w_greedy",
            "transformer_matched",
            "transformer_flop_matched",
        }:
            raise ValueError(variant)
        self.variant = variant
        self.feature_dim = feature_dim
        self.state_dim = state_dim
        self.intent_dim = intent_dim
        self.num_classes = num_classes
        self.num_actions = num_actions
        self.use_state_residual = use_state_residual
        self.use_stop = use_stop
        self.time_core = time_core
        self.evidence_mode = evidence_mode
        self.use_novelty = use_novelty
        self.use_heteroscedastic = use_heteroscedastic

        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, state_dim),
            nn.GELU(),
            nn.LayerNorm(state_dim),
            nn.Dropout(dropout),
            nn.Linear(state_dim, state_dim),
            nn.LayerNorm(state_dim),
        )
        self.evidence_head = nn.Linear(state_dim, num_classes)
        if use_state_residual:
            self.state_class_head = nn.Linear(state_dim, num_classes)
        self.reliability_head = nn.Linear(state_dim, 1)
        self.is_transformer_matched = variant in {
            "transformer_matched",
            "transformer_flop_matched",
        }
        if self.is_transformer_matched:
            # Standard self-attention temporal replacement with a narrow FFN
            # for parameter/FLOPs proximity to the gated state-space core.
            self.temporal_attention = CompactSelfAttentionBlock(
                d_model=state_dim,
                inner_dim=(
                    32 if variant == "transformer_flop_matched" else 128
                ),
                n_heads=4,
                ffn_dim=32,
                dropout=dropout,
            )
            self.time_position = nn.Parameter(torch.zeros(8, state_dim))
            self._memory: list[torch.Tensor] = []
        elif time_core == "ssm":
            self.gate = nn.Linear(state_dim * 2, state_dim)
            self.candidate = nn.Linear(state_dim, state_dim)
            self.log_rate = nn.Parameter(torch.linspace(-2.0, 0.5, state_dim))
        elif time_core == "gru":
            self.gru_input = nn.Linear(state_dim, 64)
            self.gru_cell = nn.GRUCell(64, state_dim)
        elif time_core == "causal_conv":
            self.causal_conv = nn.Conv1d(state_dim, state_dim, kernel_size=3)
            self._conv_memory: list[torch.Tensor] = []
        else:
            raise ValueError(f"Unknown time_core: {time_core}")
        self.observation_latent = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.GELU(),
            nn.Linear(state_dim, state_dim),
        )
        self.state_risk_head = nn.Linear(state_dim, 1)

        self.previous_action_embedding = nn.Linear(action_dim, action_dim)
        self.action_embedding = nn.Embedding(num_actions, state_dim)
        self.previous_action = nn.Embedding(num_actions + 1, action_dim)

        self.register_buffer("alpha_prior", torch.full((num_classes,), 0.15))

        if variant in {
            "pien",
            "w_greedy",
            "transformer_matched",
            "transformer_flop_matched",
        }:
            self.world_operators = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(state_dim),
                        nn.Linear(state_dim, state_dim),
                        nn.GELU(),
                        nn.Linear(state_dim, state_dim),
                    )
                    for _ in range(num_actions)
                ]
            )
            self.world_logvar = nn.ModuleList(
                [nn.Linear(state_dim, state_dim) for _ in range(num_actions)]
            )
            self.world_utility = nn.Sequential(
                nn.LayerNorm(state_dim),
                nn.Linear(state_dim, state_dim),
                nn.GELU(),
                nn.Linear(state_dim, 1),
            )

        if variant in {
            "pien",
            "transformer_matched",
            "transformer_flop_matched",
        }:
            # The intent code is the only high-dimensional channel entering the
            # inverse actor.  The deficit vector is low-dimensional and enters
            # through the multiplicative interaction with the intent.
            deficit_dim = num_classes + 5
            self.deficit_proj = nn.Linear(deficit_dim, intent_dim)
            self.intent_encoder = nn.Sequential(
                nn.Linear(state_dim + num_classes + 5, 96),
                nn.GELU(),
                nn.Linear(96, intent_dim),
            )
            self.goal_encoder = nn.Sequential(
                nn.Linear(state_dim, 96),
                nn.GELU(),
                nn.Linear(96, intent_dim),
            )
            self.intent_generator = nn.Sequential(
                nn.Linear(intent_dim + deficit_dim, 96),
                nn.GELU(),
                nn.Linear(96, intent_dim),
            )
            self.world_effect_head = nn.Linear(state_dim, intent_dim)
            self.effect_logit_scale = nn.Parameter(torch.tensor(1.0))
            if use_stop:
                self.stop_head = nn.Sequential(
                    nn.LayerNorm(deficit_dim),
                    nn.Linear(deficit_dim, 32),
                    nn.GELU(),
                    nn.Linear(32, 1),
                )
            self.inverse_actor = nn.Sequential(
                nn.Linear(intent_dim * 2, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 128),
                nn.GELU(),
                nn.Linear(128, num_actions),
            )
        else:
            self.direct_utility = nn.Sequential(
                nn.LayerNorm(state_dim),
                nn.Linear(state_dim, state_dim),
                nn.GELU(),
                nn.Linear(state_dim, 1),
            )

    def initial_state(self, batch: int, device: torch.device):
        if self.is_transformer_matched:
            self._memory = []
        if self.time_core == "causal_conv":
            self._conv_memory = []
        return (
            torch.zeros(batch, self.state_dim, device=device),
            self.alpha_prior.to(device).unsqueeze(0).expand(batch, -1).clone(),
        )

    def deficit(self, alpha: torch.Tensor, risk_logit: torch.Tensor) -> torch.Tensor:
        probability = alpha / alpha.sum(dim=1, keepdim=True)
        entropy = -(probability * torch.log(probability.clamp_min(1e-8))).sum(
            dim=1, keepdim=True
        )
        top_two = probability.topk(2, dim=1).values
        margin = (top_two[:, 0] - top_two[:, 1]).unsqueeze(1)
        confidence = top_two[:, :1]
        precision = torch.log(alpha.sum(dim=1, keepdim=True) + 1e-6)
        risk = torch.sigmoid(risk_logit).unsqueeze(1)
        return torch.cat(
            [probability, entropy, margin, confidence, precision, risk], dim=1
        )

    def observe(
        self,
        state: torch.Tensor,
        alpha: torch.Tensor,
        observation_count: torch.Tensor,
        features: torch.Tensor,
    ):
        projected = self.feature_proj(features.float())
        raw_increment = self.evidence_head(projected)
        increment_logits = 5.0 * torch.tanh(raw_increment / 5.0)
        increment_probability = torch.softmax(increment_logits, dim=1)
        reliability = 0.1 + 1.9 * torch.sigmoid(self.reliability_head(projected))

        current_probability = alpha / alpha.sum(dim=1, keepdim=True)
        overlap = (
            torch.sqrt(increment_probability * current_probability).sum(
                dim=1, keepdim=True
            )
        )
        novelty = (1.0 - overlap).clamp(0.0, 1.0)
        if not self.use_novelty:
            novelty = torch.ones_like(novelty)
        has_history = (observation_count > 0).float().unsqueeze(1)
        effective_reliability = reliability * (1.0 - has_history) + reliability * (
            0.2 + 0.8 * novelty
        ) * has_history
        if self.evidence_mode == "dirichlet":
            alpha_new = (
                alpha + 2.0 * effective_reliability * increment_probability
            ).clamp_max(50.0)
        elif self.evidence_mode == "prob_average":
            count = observation_count.float().unsqueeze(1)
            alpha_new = (
                alpha * count
                + effective_reliability * increment_probability
            ) / (count + 1.0)
        elif self.evidence_mode == "log_pool":
            current_log = torch.log(current_probability.clamp_min(1e-8))
            increment_log = torch.log(increment_probability.clamp_min(1e-8))
            count = observation_count.float().unsqueeze(1)
            average_log = (
                current_log * count
                + effective_reliability * increment_log
            ) / (count + effective_reliability)
            alpha_new = torch.softmax(average_log, dim=1)
        else:
            raise ValueError(f"Unknown evidence_mode: {self.evidence_mode}")

        if self.is_transformer_matched:
            self._memory.append(projected)
            sequence = torch.stack(self._memory, dim=1)
            sequence = sequence + self.time_position[: sequence.shape[1]].unsqueeze(0)
            sequence = self.temporal_attention(sequence)
            state_new = sequence.mean(dim=1)
        elif self.time_core == "gru":
            state_new = self.gru_cell(self.gru_input(projected), state)
        elif self.time_core == "causal_conv":
            self._conv_memory.append(projected)
            sequence = torch.stack(self._conv_memory, dim=2)
            padded = F.pad(sequence, (2, 0))
            state_new = self.causal_conv(padded)[:, :, -1]
        else:
            gate = torch.sigmoid(self.gate(torch.cat([state, projected], dim=1)))
            gate = gate * (0.25 + 0.75 * novelty) * (0.35 + 0.65 * has_history)
            candidate = torch.tanh(self.candidate(projected))
            # Diagonal gated state-space update.  The learned rate is constrained
            # to be positive; high novelty opens the gate more strongly.
            decay = torch.exp(-F.softplus(self.log_rate) * (0.2 + 2.0 * gate))
            state_new = decay * state + (1.0 - decay) * candidate
        return state_new, alpha_new

    def readout(self, state: torch.Tensor, alpha: torch.Tensor):
        alpha_probability = alpha / alpha.sum(dim=1, keepdim=True)
        evidence_log = torch.log(alpha_probability.clamp_min(1e-8))
        if self.use_state_residual:
            evidence_log = evidence_log + self.state_class_head(state)
        probability = torch.softmax(evidence_log, dim=1)
        risk_logit = self.state_risk_head(state).squeeze(1)
        return probability, risk_logit

    def world_distribution(self, state: torch.Tensor):
        means = []
        logvars = []
        action_states = []
        for action in range(self.num_actions):
            action_state = state + self.action_embedding.weight[action].unsqueeze(0)
            action_states.append(action_state)
            means.append(state + self.world_operators[action](action_state))
            if self.use_heteroscedastic:
                logvars.append(
                    self.world_logvar[action](action_state).clamp(-6.0, 4.0)
                )
            else:
                logvars.append(torch.zeros_like(action_state))
        return torch.stack(means, dim=1), torch.stack(logvars, dim=1), action_states

    def world_intent_effect(self, state: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "world_effect_head"):
            raise RuntimeError("Intent effects are only defined for PIEN")
        _, _, action_states = self.world_distribution(state)
        action_state = torch.stack(action_states, dim=1)
        return self.world_effect_head(action_state)

    def effect_compatibility_logits(
        self, intent: torch.Tensor, predicted_effects: torch.Tensor
    ) -> torch.Tensor:
        # Bilinear intent-effect energy.  A zero intent therefore yields all
        # zero logits; reversing intent reverses the ordering; training and
        # deployment use exactly the same expression.
        scores = torch.bmm(predicted_effects, intent.unsqueeze(-1)).squeeze(-1)
        return self.effect_logit_scale * scores / math.sqrt(self.intent_dim)

    def stop_probability(self, deficit: torch.Tensor) -> torch.Tensor:
        if not self.use_stop:
            raise RuntimeError("STOP head is disabled")
        return torch.sigmoid(self.stop_head(deficit).squeeze(-1))

    def direct_action_logits(self, state: torch.Tensor, world=None):
        if self.variant == "w_greedy":
            if world is None:
                world = self.world_distribution(state)[2]
            action_states = torch.stack(world, dim=1)
            utility = self.world_utility(action_states).squeeze(-1)
            return utility
        batch = state.shape[0]
        utility = []
        for action in range(self.num_actions):
            action_state = state + self.action_embedding.weight[action].unsqueeze(0)
            utility.append(self.direct_utility(action_state).squeeze(-1))
        return torch.stack(utility, dim=1)

    def intent_inputs(
        self,
        e_current: torch.Tensor,
        intent: torch.Tensor,
        deficit: torch.Tensor,
        previous_action: torch.Tensor,
    ) -> torch.Tensor:
        interaction = self.deficit_proj(deficit) * intent
        # v1.1 removes the previous-action shortcut.  Intent and its
        # multiplicative deficit interaction are the only actor inputs.
        return torch.cat([intent, interaction], dim=1)

    def goal_state(self, mean_goal_feature: torch.Tensor) -> torch.Tensor:
        projected = self.feature_proj(mean_goal_feature.float())
        return self.goal_encoder(projected)

    def encode_intent_evidence(
        self,
        state: torch.Tensor,
        alpha: torch.Tensor,
        risk_logit: torch.Tensor,
    ) -> torch.Tensor:
        deficit = self.deficit(alpha, risk_logit)
        return self.intent_encoder(torch.cat([state, deficit], dim=1)), deficit

    def generate_goal_intent(
        self, e_current: torch.Tensor, deficit: torch.Tensor
    ) -> torch.Tensor:
        return self.intent_generator(torch.cat([e_current, deficit], dim=1))

    def actor_logits(
        self,
        e_current: torch.Tensor,
        intent: torch.Tensor,
        deficit: torch.Tensor,
        previous_action: torch.Tensor,
    ) -> torch.Tensor:
        return self.inverse_actor(
            self.intent_inputs(
                e_current, intent, deficit, previous_action
            )
        )

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
