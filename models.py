from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .adformer import ADFormerBackbone, ADFormerForecaster
from .extended_backbones import (
    EXTENDED_BACKBONES, ExtendedForecaster, build_extended_backbone,
)


def mlp(input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


def negative_binomial_log_prob(y: torch.Tensor, mean: torch.Tensor, dispersion: torch.Tensor) -> torch.Tensor:
    # lgamma is numerically unsafe for large count targets in FP16: the three
    # gamma terms can overflow independently and produce inf-inf.  The loss is
    # a critical AMP path for the direct corrector, so evaluate the complete NB
    # expression in FP32 even when the surrounding forward pass is autocast.
    device_type = y.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        y32 = y.float().clamp_min(0)
        mean32 = mean.float().nan_to_num(nan=1e-6, posinf=1e12, neginf=1e-6).clamp(1e-6, 1e12)
        dispersion32 = dispersion.float().clamp_min(1e-4)
        return (
            torch.lgamma(y32 + dispersion32)
            - torch.lgamma(dispersion32)
            - torch.lgamma(y32 + 1)
            - dispersion32 * torch.log1p(mean32 / dispersion32)
            - y32 * torch.log1p(dispersion32 / mean32)
        )


class GraphLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, residual_gate: bool = False):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.residual_gate = residual_gate
        if residual_gate:
            self.self_linear = nn.Linear(input_dim, output_dim)
            self.gate_raw = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if adjacency.is_sparse:
            b, length, nodes, features = x.shape
            columns = x.permute(2, 0, 1, 3).reshape(nodes, -1)
            # Sparse mm doesn't support FP16 on CUDA, disable autocast for this operation
            original_dtype = columns.dtype
            with torch.autocast(device_type='cuda', enabled=False):
                columns_fp32 = columns.float()
                adjacency_fp32 = adjacency.float() if adjacency.dtype != torch.float32 else adjacency
                mixed = torch.sparse.mm(adjacency_fp32, columns_fp32)
            mixed = mixed.reshape(nodes, b, length, features).permute(1, 2, 0, 3)
            # Cast back to original dtype if needed
            if original_dtype != torch.float32:
                mixed = mixed.to(original_dtype)
        else:
            mixed = torch.einsum("ij,bljf->blif", adjacency, x)
        neighbor = self.linear(mixed)
        if self.residual_gate:
            neighbor = self.self_linear(x) + torch.sigmoid(self.gate_raw) * neighbor
        return F.relu(neighbor)


class HistoryEncoder(nn.Module):
    def __init__(self, adjacency, slots_per_week: int, hidden_dim: int, dropout: float,
                 use_graph: bool = True, graph_residual_gate: bool = True):
        super().__init__()
        adjacency = torch.as_tensor(adjacency, dtype=torch.float32)
        if not use_graph:
            adjacency = torch.eye(len(adjacency), dtype=torch.float32)
        self.register_buffer("adjacency", adjacency.to_sparse_coo().coalesce())
        self.calendar_embedding = nn.Embedding(slots_per_week, hidden_dim)
        residual_gate = use_graph and graph_residual_gate
        self.graph1 = GraphLayer(hidden_dim + 1, hidden_dim, residual_gate)
        self.graph2 = GraphLayer(hidden_dim, hidden_dim, residual_gate)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        residual = batch["history_residual"]
        calendar = self.calendar_embedding(batch["history_calendar"]).unsqueeze(2)
        calendar = calendar.expand(-1, -1, residual.shape[2], -1)
        features = torch.cat([residual.unsqueeze(-1), calendar], dim=-1)
        features = self.dropout(self.graph1(features, self.adjacency))
        features = self.dropout(self.graph2(features, self.adjacency))
        batch_size, length, nodes, width = features.shape
        sequence = features.permute(0, 2, 1, 3).reshape(batch_size * nodes, length, width)
        _, hidden = self.gru(sequence)
        return hidden[-1].reshape(batch_size, nodes, width)


class ForecastBackbone(nn.Module):
    def __init__(self, n_nodes: int, adjacency, slots_per_week: int, horizon: int,
                 hidden_dim: int, dropout: float, use_graph: bool = True,
                 graph_residual_gate: bool = True):
        super().__init__()
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.encoder = HistoryEncoder(
            adjacency, slots_per_week, hidden_dim, dropout, use_graph, graph_residual_gate,
        )
        self.region_embedding = nn.Embedding(n_nodes, hidden_dim)
        self.horizon_embedding = nn.Embedding(horizon + 1, hidden_dim)
        self.target_calendar_embedding = nn.Embedding(slots_per_week, hidden_dim)
        self.decoder = mlp(4 * hidden_dim + 1, hidden_dim, hidden_dim, dropout)
        self.base_head = mlp(hidden_dim, hidden_dim, 1, dropout)

    def decode(self, history: torch.Tensor, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, d = history.shape
        h = batch["target_profile"].shape[1]
        region = self.region_embedding(torch.arange(n, device=history.device))[None, None].expand(b, h, -1, -1)
        horizon = self.horizon_embedding(torch.arange(1, h + 1, device=history.device))[None, :, None].expand(b, -1, n, -1)
        calendar = self.target_calendar_embedding(batch["target_calendar"])[:, :, None].expand(-1, -1, n, -1)
        history = history[:, None].expand(-1, h, -1, -1)
        log_profile = torch.log(batch["target_profile"].clamp_min(1e-6)).unsqueeze(-1)
        x = self.decoder(torch.cat([history, region, horizon, calendar, log_profile], dim=-1))
        factor = F.softplus(self.base_head(x).squeeze(-1)) / math.log(2.0)
        base_mean = batch["target_profile"].clamp_min(1e-4) * factor
        return x, base_mean.clamp_min(1e-4)

    def prepare(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        history = self.encoder(batch)
        features, mean = self.decode(history, batch)
        return history, features, mean


class PointForecaster(nn.Module):
    def __init__(self, n_nodes: int, adjacency, slots_per_week: int, horizon: int,
                 hidden_dim: int, dropout: float, use_graph: bool, graph_residual_gate: bool):
        super().__init__()
        self.backbone = ForecastBackbone(
            n_nodes, adjacency, slots_per_week, horizon, hidden_dim, dropout,
            use_graph, graph_residual_gate,
        )

    def forward(self, batch: dict[str, torch.Tensor], **_) -> dict[str, torch.Tensor]:
        _, _, mean = self.backbone.prepare(batch)
        return {"mean": mean}


class ResidualMLP(nn.Module):
    """The pointwise residual block used by the official STID architecture."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class STIDBackbone(nn.Module):
    def __init__(self, n_nodes: int, history: int, horizon: int, slots_per_day: int,
                 embed_dim: int, identity_dim: int, layers: int, dropout: float,
                 hidden_dim: int):
        super().__init__()
        self.horizon = horizon
        self.slots_per_day = slots_per_day
        self.series_embedding = nn.Linear(history, embed_dim)
        self.node_embedding = nn.Embedding(n_nodes, identity_dim)
        self.time_of_day_embedding = nn.Embedding(slots_per_day, identity_dim)
        self.day_of_week_embedding = nn.Embedding(7, identity_dim)
        width = embed_dim + 3 * identity_dim
        self.encoder = nn.Sequential(*[ResidualMLP(width, dropout) for _ in range(layers)])
        self.output = nn.Linear(width, horizon)
        self.history_projection = nn.Linear(width, hidden_dim)
        self.future_projection = nn.Linear(width, horizon * hidden_dim)

    def prepare(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        history = batch["history_residual"]
        b, length, nodes = history.shape
        series = self.series_embedding(history.permute(0, 2, 1))
        node = self.node_embedding(torch.arange(nodes, device=history.device))[None].expand(b, -1, -1)
        last_calendar = batch["history_calendar"][:, -1]
        tod = self.time_of_day_embedding(last_calendar % self.slots_per_day)[:, None].expand(-1, nodes, -1)
        dow = self.day_of_week_embedding(last_calendar // self.slots_per_day)[:, None].expand(-1, nodes, -1)
        hidden = self.encoder(torch.cat([series, node, tod, dow], dim=-1))
        factor = F.softplus(self.output(hidden)) / math.log(2.0)
        mean = batch["target_profile"] * factor.transpose(1, 2)
        history_summary = self.history_projection(hidden)
        future = self.future_projection(hidden).reshape(b, nodes, self.horizon, -1).transpose(1, 2)
        return history_summary, future, mean.clamp_min(1e-4)


class STIDForecaster(nn.Module):
    """STID adapted to count panels with an explicit TAILOR feature interface."""

    def __init__(self, **kwargs):
        super().__init__()
        self.backbone = STIDBackbone(**kwargs)

    def forward(self, batch: dict[str, torch.Tensor], **_) -> dict[str, torch.Tensor]:
        _, _, mean = self.backbone.prepare(batch)
        return {"mean": mean}


class AxisSelfAttention(nn.Module):
    """Transformer block applied over time or regions, following STAEformer."""

    def __init__(self, width: int, heads: int, feed_forward_dim: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, feed_forward_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(feed_forward_dim, width),
        )
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, axis: int) -> torch.Tensor:
        b, length, nodes, width = x.shape
        if axis == 1:
            sequence = x.permute(0, 2, 1, 3).reshape(b * nodes, length, width)
            restore = lambda value: value.reshape(b, nodes, length, width).permute(0, 2, 1, 3)
        elif axis == 2:
            sequence = x.reshape(b * length, nodes, width)
            restore = lambda value: value.reshape(b, length, nodes, width)
        else:
            raise ValueError(f"Attention axis must be 1 or 2, received {axis}")
        attended, _ = self.attention(sequence, sequence, sequence, need_weights=False)
        sequence = self.norm1(sequence + self.dropout(attended))
        sequence = self.norm2(sequence + self.dropout(self.feed_forward(sequence)))
        return restore(sequence)


class STAEForecastBackbone(nn.Module):
    """STAEformer encoder with reusable horizon features for TAILOR."""

    def __init__(self, n_nodes: int, history: int, horizon: int, slots_per_day: int,
                 hidden_dim: int, input_dim: int, tod_dim: int, dow_dim: int,
                 node_dim: int, adaptive_dim: int, heads: int, layers: int,
                 feed_forward_dim: int, dropout: float):
        super().__init__()
        self.history = history
        self.horizon = horizon
        self.slots_per_day = slots_per_day
        self.input_projection = nn.Linear(1, input_dim)
        self.time_of_day_embedding = nn.Embedding(slots_per_day, tod_dim)
        self.day_of_week_embedding = nn.Embedding(7, dow_dim)
        self.node_embedding = nn.Parameter(torch.empty(n_nodes, node_dim))
        self.adaptive_embedding = nn.Parameter(torch.empty(history, n_nodes, adaptive_dim))
        nn.init.xavier_uniform_(self.node_embedding)
        nn.init.xavier_uniform_(self.adaptive_embedding)
        width = input_dim + tod_dim + dow_dim + node_dim + adaptive_dim
        if width % heads:
            raise ValueError(f"STAEformer width {width} must be divisible by {heads} heads")
        self.temporal_layers = nn.ModuleList([
            AxisSelfAttention(width, heads, feed_forward_dim, dropout) for _ in range(layers)
        ])
        self.spatial_layers = nn.ModuleList([
            AxisSelfAttention(width, heads, feed_forward_dim, dropout) for _ in range(layers)
        ])
        self.history_projection = nn.Linear(history * width, hidden_dim)
        self.future_projection = nn.Linear(history * width, horizon * hidden_dim)
        # Keep the point head identical to STAEformer's mixed projection.  The
        # two feature projections are used only by TAILOR's state process.
        self.base_output = nn.Linear(history * width, horizon)

    def prepare(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inputs = batch["history_residual"].unsqueeze(-1)
        b, length, nodes, _ = inputs.shape
        calendar = batch["history_calendar"]
        tod = self.time_of_day_embedding(calendar % self.slots_per_day)[:, :, None].expand(-1, -1, nodes, -1)
        dow = self.day_of_week_embedding(calendar // self.slots_per_day)[:, :, None].expand(-1, -1, nodes, -1)
        node = self.node_embedding[None, None].expand(b, length, -1, -1)
        adaptive = self.adaptive_embedding[None].expand(b, -1, -1, -1)
        hidden = torch.cat([self.input_projection(inputs), tod, dow, node, adaptive], dim=-1)
        for layer in self.temporal_layers:
            hidden = layer(hidden, axis=1)
        for layer in self.spatial_layers:
            hidden = layer(hidden, axis=2)
        flattened = hidden.permute(0, 2, 1, 3).reshape(b, nodes, -1)
        history_summary = self.history_projection(flattened)
        future = self.future_projection(flattened).reshape(b, nodes, self.horizon, -1).transpose(1, 2)
        factor = F.softplus(self.base_output(flattened)) / math.log(2.0)
        factor = factor.transpose(1, 2)
        mean = batch["target_profile"] * factor
        return history_summary, future, mean.clamp_min(1e-4)


class STAEformerForecaster(nn.Module):
    """Point-forecast wrapper for the TAILOR-compatible STAEformer backbone."""

    def __init__(self, **kwargs):
        super().__init__()
        self.backbone = STAEForecastBackbone(**kwargs)

    def forward(self, batch: dict[str, torch.Tensor], **_) -> dict[str, torch.Tensor]:
        _, _, mean = self.backbone.prepare(batch)
        return {"mean": mean.clamp_min(1e-4)}


class TailorModel(nn.Module):
    def __init__(self, n_nodes: int, adjacency, neighbor_adjacency, prepared_data,
                 slots_per_week: int,
                 slots_per_day: int, history: int, horizon: int,
                 hidden_dim: int, dropout: float, duration_bins: int, intensity_bins: int,
                 observation_decay: float, profile_offset: float, contextual_increases: bool,
                 graph_residual_gate: bool, backbone_type: str, stae_config: dict,
                 adformer_config: dict, stid_config: dict,
                 extended_config: dict,
                 centered_state_correction: bool, state_prior: float,
                 state_evidence_head: bool, direct_corrector: bool):
        super().__init__()
        self.n_nodes = n_nodes
        self.duration_bins = duration_bins
        self.intensity_bins = intensity_bins
        self.state_count = 1 + duration_bins * intensity_bins
        self.observation_decay = observation_decay
        self.profile_offset = profile_offset
        self.contextual_increases = contextual_increases
        self.centered_state_correction = centered_state_correction
        self.state_prior = state_prior
        self.state_evidence_head_enabled = state_evidence_head
        self.direct_corrector = direct_corrector
        if backbone_type == "staeformer":
            self.backbone = STAEForecastBackbone(
                n_nodes=n_nodes, history=history, horizon=horizon, slots_per_day=slots_per_day,
                hidden_dim=hidden_dim, **stae_config,
            )
        elif backbone_type == "adformer":
            self.backbone = ADFormerBackbone(
                data=prepared_data, history=history, horizon=horizon,
                slots_per_day=slots_per_day, hidden_dim=hidden_dim,
                **adformer_config,
            )
        elif backbone_type == "stid":
            self.backbone = STIDBackbone(
                n_nodes=n_nodes, history=history, horizon=horizon,
                slots_per_day=slots_per_day, hidden_dim=hidden_dim,
                **stid_config,
            )
        elif backbone_type == "gcn_gru":
            self.backbone = ForecastBackbone(
                n_nodes, adjacency, slots_per_week, horizon, hidden_dim, dropout,
                True, graph_residual_gate,
            )
        elif backbone_type in EXTENDED_BACKBONES:
            self.backbone = build_extended_backbone(
                backbone_type, prepared_data, extended_config,
            )
        else:
            raise ValueError(f"Unknown TAILOR backbone: {backbone_type}")
        self.register_buffer("neighbor_adjacency", torch.as_tensor(neighbor_adjacency, dtype=torch.float32).to_sparse_coo().coalesce())
        self.initial_head = mlp(hidden_dim, hidden_dim, self.state_count, dropout)
        self.state_evidence_head = mlp(hidden_dim + 2, hidden_dim, 1, dropout)
        # Start from the semi-Markov probability and learn only a residual
        # log-odds correction from the target-slot representation.
        nn.init.zeros_(self.state_evidence_head[-1].weight)
        nn.init.zeros_(self.state_evidence_head[-1].bias)
        self.intensity_embedding = nn.Embedding(intensity_bins, hidden_dim)
        self.age_embedding = nn.Embedding(duration_bins, hidden_dim)
        self.onset_head = mlp(2 * hidden_dim, hidden_dim, 1, dropout)
        self.onset_size_head = mlp(2 * hidden_dim, hidden_dim, intensity_bins, dropout)
        self.ending_head = mlp(4 * hidden_dim, hidden_dim, 1, dropout)
        self.intensity_transition = nn.Parameter(torch.eye(intensity_bins) * 2.0)
        self.increase_raw = nn.Parameter(torch.full((intensity_bins,), -2.25))
        self.increase_context_head = mlp(hidden_dim, hidden_dim, intensity_bins, dropout)
        nn.init.zeros_(self.increase_context_head[-1].weight)
        nn.init.zeros_(self.increase_context_head[-1].bias)
        self.dispersion_raw = nn.Parameter(torch.zeros(n_nodes))
        if self.direct_corrector:
            self.direct_probability_head = mlp(hidden_dim, hidden_dim, 1, dropout)
            self.direct_magnitude_head = mlp(hidden_dim, hidden_dim, 1, dropout)
            inactive = [
                self.initial_head, self.state_evidence_head, self.intensity_embedding,
                self.age_embedding, self.onset_head, self.onset_size_head,
                self.ending_head, self.increase_context_head,
            ]
            for module in inactive:
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
            self.intensity_transition.requires_grad_(False)
            self.increase_raw.requires_grad_(False)

    @property
    def increases(self) -> torch.Tensor:
        return torch.cumsum(F.softplus(self.increase_raw), dim=0)

    @property
    def dispersion(self) -> torch.Tensor:
        return F.softplus(self.dispersion_raw) + 1e-3

    def _neighbor_message(self, q: torch.Tensor, gap: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        b, n, _ = q.shape
        tail = q[:, :, 1:].reshape(b, n, self.duration_bins, self.intensity_bins).sum(2)
        encoded = torch.einsum("bnk,kd->bnd", tail, self.intensity_embedding.weight)
        freshness = torch.exp(-gap / self.observation_decay) * seen
        weighted = encoded * freshness.unsqueeze(-1)
        columns = weighted.permute(1, 0, 2).reshape(n, -1)
        # Sparse mm doesn't support FP16 on CUDA, disable autocast for this operation
        original_dtype = columns.dtype
        with torch.autocast(device_type='cuda', enabled=False):
            columns_fp32 = columns.float()
            adj_fp32 = self.neighbor_adjacency.float() if self.neighbor_adjacency.dtype != torch.float32 else self.neighbor_adjacency
            result = torch.sparse.mm(adj_fp32, columns_fp32)
        if original_dtype != torch.float32:
            result = result.to(original_dtype)
        return result.reshape(n, b, -1).permute(1, 0, 2)

    def _transition(
        self, q: torch.Tensor, x: torch.Tensor, message: torch.Tensor,
        recent_residual: torch.Tensor, gap: torch.Tensor, seen: torch.Tensor,
    ) -> torch.Tensor:
        b, n, _ = q.shape
        u = torch.cat([x, message], dim=-1)
        onset = torch.sigmoid(self.onset_head(u).squeeze(-1))
        onset_size = torch.softmax(self.onset_size_head(u), dim=-1)
        age = self.age_embedding.weight[None, None, :, None, :].expand(b, n, -1, self.intensity_bins, -1)
        intensity = self.intensity_embedding.weight[None, None, None, :, :].expand(b, n, self.duration_bins, -1, -1)
        context = u[:, :, None, None, :].expand(-1, -1, self.duration_bins, self.intensity_bins, -1)
        ending = torch.sigmoid(self.ending_head(torch.cat([context, age, intensity], dim=-1)).squeeze(-1))
        transition = torch.softmax(self.intensity_transition, dim=-1)

        base = q[:, :, 0]
        tail = q[:, :, 1:].reshape(b, n, self.duration_bins, self.intensity_bins)
        next_base = base * (1 - onset) + (tail * ending).sum(dim=(2, 3))
        continued = torch.einsum("bndk,kj->bndj", tail * (1 - ending), transition)
        next_tail = torch.zeros_like(tail)
        next_tail[:, :, 0] = base.unsqueeze(-1) * onset.unsqueeze(-1) * onset_size
        if self.duration_bins > 1:
            next_tail[:, :, 1:] += continued[:, :, :-1]
        next_tail[:, :, -1] += continued[:, :, -1]
        result = torch.cat([next_base.unsqueeze(-1), next_tail.reshape(b, n, -1)], dim=-1)
        result = result / result.sum(-1, keepdim=True).clamp_min(1e-12)
        if self.state_evidence_head_enabled:
            raw_tail = result[:, :, 1:].sum(-1).clamp(1e-5, 1 - 1e-5)
            direct_evidence = torch.stack([recent_residual, torch.log1p(gap)], dim=-1)
            evidence = self.state_evidence_head(
                torch.cat([x, direct_evidence], dim=-1)
            ).squeeze(-1)
            calibrated_tail = torch.sigmoid(torch.logit(raw_tail) + evidence)
            tail_composition = result[:, :, 1:] / raw_tail[:, :, None]
            result = torch.cat([
                (1 - calibrated_tail).unsqueeze(-1),
                calibrated_tail.unsqueeze(-1) * tail_composition,
            ], dim=-1)
        return result

    def prepare_forecast(self, batch: dict[str, torch.Tensor]):
        return self.backbone.prepare(batch)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        reveal_steps: torch.Tensor | None = None,
        prepared=None,
        bayes_update: bool = True,
    ) -> dict[str, torch.Tensor]:
        history, x, base_mean = prepared if prepared is not None else self.prepare_forecast(batch)
        if self.direct_corrector:
            # Direct-corrector heads are an ablation, but still need a valid
            # non-negative predictive distribution. Evaluate their scalar
            # transforms in FP32 and bound logits before softplus/sigmoid so an
            # optimizer excursion cannot create inf predictions under AMP.
            probability_logit = self.direct_probability_head(x).squeeze(-1).float().clamp(-20, 20)
            magnitude_logit = self.direct_magnitude_head(x).squeeze(-1).float().clamp(-20, 20)
            probability = torch.sigmoid(probability_logit)
            scale = batch["target_profile"].float() + self.profile_offset
            magnitude = scale * F.softplus(magnitude_logit)
            base_component = (base_mean - self.state_prior * magnitude).clamp_min(1e-4)
            peak_component = (base_mean + (1 - self.state_prior) * magnitude).clamp_min(1e-4)
            weights = torch.stack([1 - probability, probability], dim=-1)
            component_means = torch.stack([base_component, peak_component], dim=-1)
            mean = (weights * component_means).sum(-1)
            output = {
                "mean": mean,
                "state_weights": weights,
                "base_mean": base_mean,
                "component_means": component_means,
                "tail_state_probability": probability,
                "conditional_uplift": magnitude,
                "relative_increases": (magnitude / scale.clamp_min(1e-6)).unsqueeze(-1),
                "dispersion": self.dispersion,
            }
            if "target" in batch:
                dispersion = self.dispersion[None, None, :, None]
                component_log_prob = negative_binomial_log_prob(
                    batch["target"].unsqueeze(-1), component_means, dispersion,
                )
                output["log_prob"] = torch.logsumexp(
                    torch.log(weights.clamp_min(1e-12)) + component_log_prob, dim=-1,
                )
            return output
        q = torch.softmax(self.initial_head(history), dim=-1)
        gap = batch["initial_gap"].clone()
        seen = batch["initial_seen"].clone()
        recent_residual = batch["history_residual"][:, -1].clone()
        b, h, n = base_mean.shape
        if reveal_steps is None:
            reveal_steps = torch.zeros(b, dtype=torch.long, device=base_mean.device)
        dispersion = self.dispersion[None, :, None]
        means, weights, component_means, conditional_uplifts, relative_increases, log_probs = [], [], [], [], [], []
        for step in range(h):
            message = self._neighbor_message(q, gap, seen)
            q_pred = self._transition(
                q, x[:, step], message, recent_residual, gap, seen,
            )
            scale = batch["target_profile"][:, step] + self.profile_offset
            # The global ordered template gives every city a stable starting
            # point.  A zero-initialized context head then adapts the ordered
            # increase sizes to the region and target slot.
            adjustment = self.increase_context_head(x[:, step]) if self.contextual_increases else 0.0
            increments = F.softplus(self.increase_raw + adjustment)
            relative = torch.cumsum(increments, dim=-1)
            if relative.ndim == 1:
                relative = relative[None, None, :].expand(b, n, -1)
            tail_delta = relative[:, :, None, :].expand(-1, -1, self.duration_bins, -1).reshape(b, n, -1)
            state_delta = torch.cat([torch.zeros_like(tail_delta[:, :, :1]), tail_delta], dim=-1)
            component_uplift = scale[:, :, None] * state_delta
            tail_probability = q_pred[:, :, 1:].sum(-1)
            conditional_uplift = (
                q_pred[:, :, 1:] * component_uplift[:, :, 1:]
            ).sum(-1) / tail_probability.clamp_min(1e-6)
            # Center the state innovation around its training prevalence.  A
            # probability above the prior raises the forecast; a probability
            # below the prior lowers it.  This lets the state branch
            # redistribute a fixed base forecast instead of adding a positive
            # bias to every region and slot.
            center = (
                self.state_prior * conditional_uplift
                if self.centered_state_correction else torch.zeros_like(conditional_uplift)
            )
            component_mean = (base_mean[:, step, :, None] + component_uplift - center[..., None]).clamp_min(1e-4)
            predictive_mean = (q_pred * component_mean).sum(-1)
            means.append(predictive_mean)
            weights.append(q_pred)
            component_means.append(component_mean)
            conditional_uplifts.append(conditional_uplift)
            relative_increases.append(relative)
            if "target" in batch:
                y = batch["target"][:, step, :, None]
                component_log_prob = negative_binomial_log_prob(y, component_mean, dispersion)
                mixture_log_prob = torch.logsumexp(torch.log(q_pred.clamp_min(1e-12)) + component_log_prob, dim=-1)
                log_probs.append(mixture_log_prob)
                posterior = torch.softmax(torch.log(q_pred.clamp_min(1e-12)) + component_log_prob, dim=-1)
                reveal = (step < reveal_steps)[:, None] & batch["target_mask"][:, step].bool()
                assimilated = posterior if bayes_update else q_pred
                q = torch.where(reveal[:, :, None], assimilated, q_pred)
                revealed_residual = torch.log(
                    (batch["target"][:, step] + self.profile_offset)
                    / (batch["target_profile"][:, step] + self.profile_offset)
                )
                recent_residual = torch.where(
                    reveal, revealed_residual, recent_residual,
                )
                gap = torch.where(reveal, torch.zeros_like(gap), torch.clamp(gap + 1, max=batch["history_gap"].shape[1]))
                seen = torch.where(reveal, torch.ones_like(seen), seen)
            else:
                q = q_pred
                gap = torch.clamp(gap + 1, max=batch["history_gap"].shape[1])
        output = {
            "mean": torch.stack(means, dim=1),
            "state_weights": torch.stack(weights, dim=1),
            "base_mean": base_mean,
            "component_means": torch.stack(component_means, dim=1),
            "tail_state_probability": torch.stack([value[:, :, 1:].sum(-1) for value in weights], dim=1),
            "conditional_uplift": torch.stack(conditional_uplifts, dim=1),
            "relative_increases": torch.stack(relative_increases, dim=1),
            "dispersion": self.dispersion,
        }
        if log_probs:
            output["log_prob"] = torch.stack(log_probs, dim=1)
        return output


def build_model(name: str, data, config: dict) -> nn.Module:
    model = config["model"]
    dataset = config["dataset"]
    common = dict(
        n_nodes=data.values.shape[1], adjacency=data.adjacency,
        slots_per_week=int(dataset["slots_per_week"]), horizon=int(config["data"]["horizon"]),
        hidden_dim=int(model["hidden_dim"]), dropout=float(model["dropout"]),
        graph_residual_gate=bool(model.get("graph_residual_gate", True)),
    )
    stae_config = dict(
        input_dim=int(model.get("stae_input_dim", 16)), tod_dim=int(model.get("stae_tod_dim", 8)),
        dow_dim=int(model.get("stae_dow_dim", 8)), node_dim=int(model.get("stae_node_dim", 8)),
        adaptive_dim=int(model.get("stae_adaptive_dim", 32)), heads=int(model.get("stae_heads", 4)),
        layers=int(model.get("stae_layers", 2)),
        feed_forward_dim=int(model.get("stae_feed_forward_dim", 128)),
        dropout=float(model.get("stae_dropout", 0.1)),
    )
    stid_config = dict(
        embed_dim=int(model.get("stid_embed_dim", 32)),
        identity_dim=int(model.get("stid_identity_dim", 32)),
        layers=int(model.get("stid_layers", 3)),
        dropout=float(model.get("stid_dropout", 0.15)),
    )
    adformer_config = dict(
        width=int(model.get("adformer_width", 64)),
        skip_dim=int(model.get("adformer_skip_dim", 256)),
        depth=int(model.get("adformer_depth", 6)),
        heads=tuple(model.get("adformer_heads", [3, 2, 2, 1])),
        cluster_targets=tuple(model.get("adformer_cluster_targets", [64, 16])),
        segments=int(model.get("adformer_segments", 2)),
        mlp_ratio=float(model.get("adformer_mlp_ratio", 4.0)),
        attention_dropout=float(model.get("adformer_attention_dropout", 0.0)),
        aggregation_dropout=float(model.get("adformer_aggregation_dropout", 0.1)),
        max_drop_path=float(model.get("adformer_drop_path", 0.3)),
    )
    if name == "gru":
        return PointForecaster(**common, use_graph=False)
    if name == "gcn_gru":
        return PointForecaster(**common, use_graph=True)
    if name == "stid":
        return STIDForecaster(
            n_nodes=data.values.shape[1], history=int(config["data"]["history"]),
            horizon=int(config["data"]["horizon"]),
            slots_per_day=int(dataset["slots_per_day"]),
            **stid_config,
            hidden_dim=int(model["hidden_dim"]),
        )
    if name == "staeformer":
        return STAEformerForecaster(
            n_nodes=data.values.shape[1], history=int(config["data"]["history"]),
            horizon=int(config["data"]["horizon"]), slots_per_day=int(dataset["slots_per_day"]),
            hidden_dim=int(model["hidden_dim"]), **stae_config,
        )
    if name == "adformer":
        return ADFormerForecaster(
            data=data, history=int(config["data"]["history"]),
            horizon=int(config["data"]["horizon"]),
            slots_per_day=int(dataset["slots_per_day"]),
            hidden_dim=int(model["hidden_dim"]), **adformer_config,
        )
    if name in EXTENDED_BACKBONES:
        return ExtendedForecaster(build_extended_backbone(name, data, config))
    if name == "tailor":
        return TailorModel(
            **common, neighbor_adjacency=data.neighbor_adjacency, prepared_data=data,
            slots_per_day=int(dataset["slots_per_day"]), history=int(config["data"]["history"]),
            duration_bins=int(model["duration_bins"]), intensity_bins=int(model["intensity_bins"]),
            observation_decay=float(model["observation_decay"]),
            profile_offset=float(config["data"]["profile_offset"]),
            contextual_increases=bool(model.get("contextual_increases", True)),
            backbone_type=str(model.get("tailor_backbone", "gcn_gru")), stae_config=stae_config,
            adformer_config=adformer_config, stid_config=stid_config,
            extended_config=config,
            centered_state_correction=bool(model.get("centered_state_correction", False)),
            state_prior=float(model.get("state_prior", 0.10)),
            state_evidence_head=bool(model.get("state_evidence_head", True)),
            direct_corrector=bool(model.get("direct_corrector", False)),
        )
    raise ValueError(f"Unknown model: {name}")
