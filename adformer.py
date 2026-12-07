from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _training_signatures(data, slots_per_day: int) -> np.ndarray:
    """Build train-only functional signatures for ADFormer's region hierarchy."""
    selected = data.split == 0
    values = np.log1p(data.values[selected].astype(np.float64))
    mask = data.mask[selected].astype(bool)
    tod = data.calendar[selected] % slots_per_day
    sums = np.zeros((slots_per_day, values.shape[1]), dtype=np.float64)
    counts = np.zeros_like(sums)
    for slot in range(slots_per_day):
        rows = tod == slot
        if not rows.any():
            continue
        observed = mask[rows]
        sums[slot] = (values[rows] * observed).sum(0)
        counts[slot] = observed.sum(0)
    signatures = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0).T
    signatures -= signatures.mean(1, keepdims=True)
    scale = signatures.std(1, keepdims=True)
    signatures /= np.maximum(scale, 1e-6)
    return signatures.astype(np.float32)


def _deterministic_kmeans(x: np.ndarray, clusters: int, iterations: int = 30) -> np.ndarray:
    """Small dependency-free k-means used only to build fixed functional groups."""
    n = len(x)
    clusters = max(1, min(int(clusters), n))
    if clusters == n:
        return np.arange(n, dtype=np.int64)
    norms = np.square(x).sum(1)
    centers = [int(np.argmax(norms))]
    nearest = np.square(x - x[centers[0]]).sum(1)
    for _ in range(1, clusters):
        index = int(np.argmax(nearest))
        centers.append(index)
        nearest = np.minimum(nearest, np.square(x - x[index]).sum(1))
    centers_array = x[np.asarray(centers)].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iterations):
        distance = (
            np.square(x).sum(1, keepdims=True)
            + np.square(centers_array).sum(1)[None]
            - 2 * x @ centers_array.T
        )
        next_labels = distance.argmin(1)
        counts = np.bincount(next_labels, minlength=clusters)
        for empty in np.flatnonzero(counts == 0):
            donor = int(np.argmax(counts))
            donor_members = np.flatnonzero(next_labels == donor)
            if len(donor_members) <= 1:
                break
            donor_distance = np.square(x[donor_members] - centers_array[donor]).sum(1)
            moved = int(donor_members[np.argmax(donor_distance)])
            next_labels[moved] = empty
            counts[donor] -= 1
            counts[empty] += 1
        if np.array_equal(next_labels, labels) and _:
            break
        labels = next_labels
        for cluster in range(clusters):
            members = x[labels == cluster]
            if len(members):
                centers_array[cluster] = members.mean(0)
    return labels


def functional_cluster_maps(data, slots_per_day: int, targets: list[int]) -> list[torch.Tensor]:
    """Return cumulative cluster-to-region maps from training demand only.

    ADFormer groups regions by historical demand shape.  Its released code uses
    DTW plus agglomeration.  For panels with up to 1,024 regions, the same
    functional grouping is computed from standardized mean daily signatures
    and deterministic k-means so that every seed receives an identical,
    train-only hierarchy without an O(N^2) preprocessing dependency.
    """
    signatures = _training_signatures(data, slots_per_day)
    original_count = len(signatures)
    previous_features = signatures
    cumulative = np.eye(original_count, dtype=np.float32)
    maps: list[torch.Tensor] = []
    for target in targets:
        target = max(1, min(int(target), len(previous_features)))
        labels = _deterministic_kmeans(previous_features, target)
        level = np.zeros((target, len(previous_features)), dtype=np.float32)
        level[labels, np.arange(len(previous_features))] = 1.0
        cumulative = level @ cumulative
        maps.append(torch.from_numpy(cumulative.copy()))
        denominator = level.sum(1, keepdims=True).clip(min=1)
        previous_features = (level @ previous_features) / denominator
    return maps


class DropPath(nn.Module):
    def __init__(self, probability: float):
        super().__init__()
        self.probability = float(probability)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0:
            return x
        keep = 1 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x * random.floor() / keep


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight


class ADDataEmbedding(nn.Module):
    def __init__(self, input_dim: int, width: int, nodes: int, slots_per_day: int, history: int):
        super().__init__()
        self.slots_per_day = slots_per_day
        self.value = nn.Linear(input_dim, width)
        self.tod = nn.Embedding(slots_per_day, width)
        self.dow = nn.Embedding(7, width)
        self.node = nn.Parameter(torch.empty(nodes, width))
        nn.init.xavier_uniform_(self.node)
        position = torch.arange(history, dtype=torch.float32)[:, None]
        divisor = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
        encoding = torch.zeros(history, width)
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor[: encoding[:, 1::2].shape[1]])
        self.register_buffer("position", encoding)

    def forward(self, values: torch.Tensor, calendar: torch.Tensor) -> torch.Tensor:
        b, length, nodes, _ = values.shape
        tod = self.tod(calendar % self.slots_per_day)[:, :, None]
        dow = self.dow(calendar // self.slots_per_day)[:, :, None]
        return (
            self.value(values) + tod + dow
            + self.node[None, None].expand(b, length, nodes, -1)
            + self.position[None, :length, None]
        )


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout: float, training: bool) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout if training else 0.0)


class DifferentialSpatialAttention(nn.Module):
    def __init__(self, width: int, output_dim: int, heads: int, layer_index: int, dropout: float):
        super().__init__()
        if output_dim % (2 * heads):
            raise ValueError("Differential spatial width must be divisible by twice its head count")
        self.heads = heads
        self.half_head = output_dim // (2 * heads)
        self.q = nn.Linear(width, output_dim, bias=False)
        self.k = nn.Linear(width, output_dim, bias=False)
        self.v = nn.Linear(width, output_dim, bias=False)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * (layer_index - 1))
        self.lambda_q1 = nn.Parameter(torch.randn(self.half_head) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.half_head) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.half_head) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.half_head) * 0.1)
        self.norm = RMSNorm(2 * self.half_head)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length, nodes, _ = x.shape
        shape = (b * length, nodes, self.heads, 2 * self.half_head)
        q = self.q(x).reshape(shape).permute(0, 2, 1, 3)
        k = self.k(x).reshape(shape).permute(0, 2, 1, 3)
        v = self.v(x).reshape(shape).permute(0, 2, 1, 3)
        q1, q2 = q.chunk(2, -1)
        k1, k2 = k.chunk(2, -1)
        v1, v2 = v.chunk(2, -1)
        first = torch.cat([
            _sdpa(q1, k1, v1, self.dropout, self.training),
            _sdpa(q1, k1, v2, self.dropout, self.training),
        ], -1)
        second = torch.cat([
            _sdpa(q2, k2, v1, self.dropout, self.training),
            _sdpa(q2, k2, v2, self.dropout, self.training),
        ], -1)
        coefficient = (
            torch.exp((self.lambda_q1 * self.lambda_k1).sum())
            - torch.exp((self.lambda_q2 * self.lambda_k2).sum())
            + self.lambda_init
        )
        output = self.norm(first - coefficient * second) * (1 - self.lambda_init)
        return output.permute(0, 2, 1, 3).reshape(b, length, nodes, -1)


class ClusterSpatialAttention(nn.Module):
    def __init__(self, width: int, output_dim: int, heads: int, membership: torch.Tensor, dropout: float):
        super().__init__()
        if output_dim % heads:
            raise ValueError("Cluster spatial width must be divisible by its head count")
        self.heads = heads
        self.head_dim = output_dim // heads
        self.q = nn.Linear(width, output_dim, bias=False)
        self.k = nn.Linear(width, output_dim, bias=False)
        self.v = nn.Linear(width, output_dim, bias=False)
        self.register_buffer("membership", membership.float())
        self.separation = nn.Parameter(torch.randn_like(membership.float()) * membership.float())
        self.dropout = dropout

    def forward(self, clusters: torch.Tensor) -> torch.Tensor:
        b, length, count, _ = clusters.shape
        shape = (b, length, count, self.heads, self.head_dim)
        q = self.q(clusters).reshape(shape).permute(0, 1, 3, 2, 4)
        k = self.k(clusters).reshape(shape).permute(0, 1, 3, 2, 4)
        v = self.v(clusters).reshape(shape).permute(0, 1, 3, 2, 4)
        score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        node_score = torch.einsum("mn,blhmk->blhnk", self.separation, score)
        weights = F.softmax(node_score, dim=-1)
        weights = F.dropout(weights, self.dropout, self.training)
        output = torch.matmul(weights, v)
        return output.permute(0, 1, 3, 2, 4).reshape(b, length, self.membership.shape[1], -1)


class TemporalSelfAttention(nn.Module):
    def __init__(self, width: int, output_dim: int, heads: int, dropout: float):
        super().__init__()
        if output_dim % heads:
            raise ValueError("Temporal width must be divisible by its head count")
        self.heads = heads
        self.head_dim = output_dim // heads
        self.q = nn.Linear(width, output_dim, bias=False)
        self.k = nn.Linear(width, output_dim, bias=False)
        self.v = nn.Linear(width, output_dim, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length, nodes, _ = x.shape
        shape = (b * nodes, length, self.heads, self.head_dim)
        def project(layer):
            return layer(x).permute(0, 2, 1, 3).reshape(shape).permute(0, 2, 1, 3)
        output = _sdpa(project(self.q), project(self.k), project(self.v), self.dropout, self.training)
        return output.permute(0, 2, 1, 3).reshape(b, nodes, length, -1).permute(0, 2, 1, 3)


class TemporalAggregationAttention(nn.Module):
    def __init__(self, width: int, output_dim: int, heads: int, nodes: int,
                 segments: int, dropout: float):
        super().__init__()
        if output_dim % heads:
            raise ValueError("Aggregated temporal width must be divisible by its head count")
        self.heads = heads
        self.head_dim = output_dim // heads
        self.segments = segments
        self.q = nn.Parameter(torch.randn(nodes, segments, output_dim) * 0.02)
        self.k = nn.Linear(width, output_dim, bias=False)
        self.v = nn.Linear(width, output_dim, bias=False)
        self.restore = nn.Linear(8, segments)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, calendar: torch.Tensor, slots_per_day: int) -> torch.Tensor:
        b, length, nodes, _ = x.shape
        q = self.q[None].expand(b, -1, -1, -1).reshape(b, nodes, self.segments, self.heads, self.head_dim).permute(0, 1, 3, 2, 4)
        shape = (b, length, nodes, self.heads, self.head_dim)
        k = self.k(x).reshape(shape).permute(0, 2, 3, 1, 4)
        v = self.v(x).reshape(shape).permute(0, 2, 3, 1, 4)
        score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        tod = (calendar % slots_per_day).to(x.dtype) / max(slots_per_day - 1, 1)
        dow = F.one_hot(calendar // slots_per_day, 7).to(x.dtype)
        time_info = torch.cat([tod.unsqueeze(-1), dow], -1)
        restoration = self.restore(time_info)[:, None].expand(-1, nodes, -1, -1)
        restored_score = torch.einsum("bnlp,bnhpk->bnhlk", restoration, score)
        weights = F.softmax(restored_score, dim=-1)
        weights = F.dropout(weights, self.dropout, self.training)
        output = torch.matmul(weights, v)
        return output.permute(0, 3, 1, 2, 4).reshape(b, length, nodes, -1)


class ADFormerBlock(nn.Module):
    def __init__(self, width: int, heads: tuple[int, int, int, int], layer_index: int,
                 cluster_maps: list[torch.Tensor], nodes: int, segments: int,
                 mlp_ratio: float, attention_dropout: float, aggregation_dropout: float,
                 drop_path: float):
        super().__init__()
        total_heads = sum(heads)
        if width % total_heads:
            raise ValueError("ADFormer width must be divisible by the sum of branch heads")
        unit = width // total_heads
        s_dim, sc_dim, t_dim, ta_dim = (unit * value for value in heads)
        self.spatial = DifferentialSpatialAttention(width, s_dim, heads[0], layer_index, attention_dropout)
        self.cluster = nn.ModuleList([
            ClusterSpatialAttention(width, sc_dim, heads[1], membership, aggregation_dropout)
            for membership in cluster_maps
        ])
        self.cluster_projection = nn.Linear(sc_dim, sc_dim)
        self.temporal = TemporalSelfAttention(width, t_dim, heads[2], attention_dropout)
        self.temporal_aggregate = TemporalAggregationAttention(
            width, ta_dim, heads[3], nodes, segments, aggregation_dropout,
        )
        self.output = nn.Linear(width, width, bias=False)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, int(width * mlp_ratio)), nn.GELU(),
            nn.Linear(int(width * mlp_ratio), width),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, cluster_inputs: list[torch.Tensor],
                calendar: torch.Tensor, slots_per_day: int) -> torch.Tensor:
        cluster_output = sum(layer(value) for layer, value in zip(self.cluster, cluster_inputs))
        combined = torch.cat([
            self.spatial(x), self.cluster_projection(cluster_output), self.temporal(x),
            self.temporal_aggregate(x, calendar, slots_per_day),
        ], -1)
        hidden = self.norm1(x + self.drop_path(self.output(combined)))
        return self.norm2(hidden + self.drop_path(self.mlp(hidden)))


class ADFormerBackbone(nn.Module):
    """ADFormer adapted to the common causal taxi-demand protocol."""

    def __init__(self, data, history: int, horizon: int, slots_per_day: int,
                 hidden_dim: int, width: int = 64, skip_dim: int = 256, depth: int = 6,
                 heads: tuple[int, int, int, int] = (3, 2, 2, 1),
                 cluster_targets: tuple[int, int] = (64, 16), segments: int = 2,
                 mlp_ratio: float = 4.0, attention_dropout: float = 0.0,
                 aggregation_dropout: float = 0.1, max_drop_path: float = 0.3):
        super().__init__()
        self.history = history
        self.horizon = horizon
        self.slots_per_day = slots_per_day
        nodes = data.values.shape[1]
        targets = []
        previous = nodes
        for requested in cluster_targets:
            target = min(int(requested), max(1, previous))
            if target == previous and previous > 1:
                target = max(1, previous // 2)
            targets.append(target)
            previous = target
        maps = functional_cluster_maps(data, slots_per_day, targets)
        self.register_buffer("cluster_level_count", torch.tensor([len(m) for m in maps]))
        self.input_embedding = ADDataEmbedding(1, width, nodes, slots_per_day, history)
        self.cluster_embeddings = nn.ModuleList([
            ADDataEmbedding(1, width, membership.shape[0], slots_per_day, history)
            for membership in maps
        ])
        for index, membership in enumerate(maps):
            self.register_buffer(f"cluster_map_{index}", membership)
        drop_rates = torch.linspace(0, max_drop_path, depth).tolist()
        self.blocks = nn.ModuleList([
            ADFormerBlock(
                width, heads, index + 1, maps, nodes, segments, mlp_ratio,
                attention_dropout, aggregation_dropout, drop_rates[index],
            )
            for index in range(depth)
        ])
        # Preserve ADFormer's published output path: accumulate a wide skip
        # feature from every encoder block, project history to the requested
        # horizon, then collapse the skip channels to one demand value.
        self.skip = nn.ModuleList([nn.Linear(width, skip_dim) for _ in range(depth)])
        self.output_time = nn.Linear(history, horizon)
        self.output_channel = nn.Linear(skip_dim, 1)
        self.history_projection = nn.Linear(history * width, hidden_dim)
        self.future_projection = nn.Linear(history * width, horizon * hidden_dim)

    def _maps(self) -> list[torch.Tensor]:
        return [getattr(self, f"cluster_map_{index}") for index in range(len(self.cluster_embeddings))]

    def prepare(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = batch["history_residual"].unsqueeze(-1)
        calendar = batch["history_calendar"]
        x = self.input_embedding(raw, calendar)
        cluster_inputs = []
        for membership, embedding in zip(self._maps(), self.cluster_embeddings):
            normalized = membership / membership.sum(1, keepdim=True).clamp_min(1)
            aggregated = torch.einsum("mn,blnf->blmf", normalized, raw)
            cluster_inputs.append(embedding(aggregated, calendar))
        skip = []
        for block, projection in zip(self.blocks, self.skip):
            x = block(x, cluster_inputs, calendar, self.slots_per_day)
            skip.append(projection(x))
        skip_sum = torch.stack(skip).sum(0)
        b, length, nodes, width = x.shape
        flattened = x.permute(0, 2, 1, 3).reshape(b, nodes, length * width)
        history_summary = self.history_projection(flattened)
        future = self.future_projection(flattened).reshape(b, nodes, self.horizon, -1).transpose(1, 2)
        point = F.relu(skip_sum).permute(0, 2, 3, 1)
        point = self.output_time(point).permute(0, 3, 1, 2)
        log_factor = self.output_channel(F.relu(point)).squeeze(-1)
        factor = F.softplus(log_factor) / math.log(2.0)
        mean = batch["target_profile"] * factor
        return history_summary, future, mean.clamp_min(1e-4)


class ADFormerForecaster(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.backbone = ADFormerBackbone(**kwargs)

    def forward(self, batch: dict[str, torch.Tensor], **_) -> dict[str, torch.Tensor]:
        _, _, mean = self.backbone.prepare(batch)
        return {"mean": mean}
