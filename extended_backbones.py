"""TAILOR-compatible implementations of additional forecasting backbones."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def norm_graph(value):
    graph = torch.as_tensor(value, dtype=torch.float32)
    graph = graph + torch.eye(graph.shape[0])
    degree = graph.sum(-1).clamp_min(1e-6)
    return degree.rsqrt()[:, None] * graph * degree.rsqrt()[None, :]


class Head(nn.Module):
    def __init__(self, width, hidden, horizon):
        super().__init__()
        self.horizon = horizon
        self.history_projection = nn.Linear(width, hidden)
        self.future_projection = nn.Linear(width, horizon * hidden)
        self.output = nn.Linear(width, horizon)

    def forward(self, x, profile):
        history = self.history_projection(x)
        future = self.future_projection(x).reshape(x.shape[0], x.shape[1], self.horizon, -1).transpose(1, 2)
        factor = F.softplus(self.output(x)).transpose(1, 2) / math.log(2.0)
        return history, future, (profile * factor).clamp_min(1e-4)


class ExtendedForecaster(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, batch, **_):
        return {"mean": self.backbone.prepare(batch)[2]}


class LSTMBackbone(nn.Module):
    def __init__(self, horizon, hidden, layers, dropout, **_):
        super().__init__()
        self.input = nn.Linear(1, hidden)
        self.rnn = nn.LSTM(hidden, hidden, layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.head = Head(hidden, hidden, horizon)

    def prepare(self, batch):
        x = batch["history_residual"].permute(0, 2, 1).unsqueeze(-1)
        b, n, t, _ = x.shape
        _, (state, _) = self.rnn(self.input(x).reshape(b * n, t, -1))
        return self.head(state[-1].reshape(b, n, -1), batch["target_profile"])


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.dilation = dilation
        self.filter = nn.Conv1d(width, width, 3, dilation=dilation)
        self.gate = nn.Conv1d(width, width, 3, dilation=dilation)
        self.project = nn.Conv1d(width, width, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        padded = F.pad(x, (2 * self.dilation, 0))
        value = torch.tanh(self.filter(padded)) * torch.sigmoid(self.gate(padded))
        return x + self.dropout(self.project(value))


class TCNBackbone(nn.Module):
    def __init__(self, horizon, hidden, layers, dropout, **_):
        super().__init__()
        self.input = nn.Conv1d(1, hidden, 1)
        self.blocks = nn.ModuleList(TemporalBlock(hidden, 2 ** i, dropout) for i in range(layers))
        self.head = Head(hidden, hidden, horizon)

    def prepare(self, batch):
        raw = batch["history_residual"].permute(0, 2, 1)
        b, n, t = raw.shape
        x = self.input(raw.reshape(b * n, 1, t))
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, :, -1].reshape(b, n, -1), batch["target_profile"])


class GraphGRUCell(nn.Module):
    def __init__(self, nodes, hidden, adjacency, adaptive=False, node_dim=16):
        super().__init__()
        self.hidden = hidden
        self.adaptive = adaptive
        self.register_buffer("fixed", norm_graph(adjacency))
        if adaptive:
            self.embedding = nn.Parameter(torch.empty(nodes, node_dim))
            nn.init.xavier_uniform_(self.embedding)
        self.gates = nn.Linear(3 * (hidden + 1), 2 * hidden)
        self.candidate = nn.Linear(3 * (hidden + 1), hidden)

    def graph(self):
        if not self.adaptive:
            return self.fixed
        return torch.softmax(F.relu(self.embedding @ self.embedding.T), -1)

    def diffuse(self, x):
        graph = self.graph()
        return torch.cat([x, torch.einsum("ij,bjf->bif", graph, x),
                          torch.einsum("ji,bjf->bif", graph, x)], -1)

    def forward(self, x, state):
        reset, update = torch.sigmoid(self.gates(self.diffuse(torch.cat([x, state], -1)))).chunk(2, -1)
        candidate = torch.tanh(self.candidate(self.diffuse(torch.cat([x, reset * state], -1))))
        return update * state + (1 - update) * candidate


class GraphRecurrentBackbone(nn.Module):
    def __init__(self, nodes, adjacency, horizon, hidden, adaptive=False, node_dim=16, **_):
        super().__init__()
        self.cell = GraphGRUCell(nodes, hidden, adjacency, adaptive, node_dim)
        self.head = Head(hidden, hidden, horizon)

    def prepare(self, batch):
        x = batch["history_residual"]
        state = x.new_zeros(x.shape[0], x.shape[2], self.cell.hidden)
        for step in range(x.shape[1]):
            state = self.cell(x[:, step].unsqueeze(-1), state)
        return self.head(state, batch["target_profile"])


class GraphTemporalBackbone(nn.Module):
    def __init__(self, nodes, adjacency, horizon, hidden, layers, dropout,
                 adaptive=False, node_dim=16, inception=False, **_):
        super().__init__()
        self.adaptive = adaptive
        self.inception = inception
        self.register_buffer("fixed", norm_graph(adjacency))
        if adaptive:
            self.source = nn.Parameter(torch.empty(nodes, node_dim))
            self.target = nn.Parameter(torch.empty(node_dim, nodes))
            nn.init.xavier_uniform_(self.source)
            nn.init.xavier_uniform_(self.target)
        self.input = nn.Conv1d(1, hidden, 1)
        self.blocks = nn.ModuleList(TemporalBlock(hidden, 2 ** (i % 3), dropout) for i in range(layers))
        self.mix = nn.ModuleList(nn.Conv1d(2 * hidden, hidden, 1) for _ in range(layers))
        self.head = Head(hidden, hidden, horizon)

    def graph(self):
        return torch.softmax(F.relu(self.source @ self.target), -1) if self.adaptive else self.fixed

    def prepare(self, batch):
        raw = batch["history_residual"].permute(0, 2, 1)
        b, n, t = raw.shape
        x = self.input(raw.reshape(b * n, 1, t)).reshape(b, n, -1, t)
        graph = self.graph()
        for block, mix in zip(self.blocks, self.mix):
            width = x.shape[2]
            temporal = block(x.reshape(b * n, width, t)).reshape(b, n, width, t)
            spatial = torch.einsum("ij,bjft->bift", graph, temporal)
            x = F.relu(mix(torch.cat([temporal, spatial], 2).reshape(b * n, 2 * width, t))).reshape(b, n, width, t)
        return self.head(x[:, :, :, -1], batch["target_profile"])


class D2STGNNBackbone(nn.Module):
    def __init__(self, nodes, adjacency, horizon, hidden, layers, dropout, node_dim=16, **_):
        super().__init__()
        self.node = nn.Parameter(torch.empty(nodes, node_dim))
        nn.init.xavier_uniform_(self.node)
        self.input = nn.Linear(1, hidden)
        self.gate = nn.Linear(hidden, hidden)
        drop = dropout if layers > 1 else 0.0
        self.inherent = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=drop)
        self.diffusion = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=drop)
        self.merge = nn.Linear(2 * hidden, hidden)
        self.head = Head(hidden, hidden, horizon)

    def prepare(self, batch):
        x = self.input(batch["history_residual"].unsqueeze(-1))
        context = x.mean(1)
        dynamic = torch.softmax(F.relu(self.node @ self.node.T) +
                                torch.einsum("bif,bjf->bij", context, context) / math.sqrt(context.shape[-1]), -1)
        spread = torch.einsum("bij,btjf->btif", dynamic, x)
        gate = torch.sigmoid(self.gate(x))
        b, t, n, d = x.shape
        _, inherent = self.inherent((x - gate * spread).permute(0, 2, 1, 3).reshape(b * n, t, d))
        _, diffusion = self.diffusion((gate * spread).permute(0, 2, 1, 3).reshape(b * n, t, d))
        encoded = self.merge(torch.cat([inherent[-1], diffusion[-1]], -1)).reshape(b, n, d)
        return self.head(encoded, batch["target_profile"])


class AttentionBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * width, width))
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x):
        attended, _ = self.attention(x, x, x, need_weights=False)
        x = self.norm1(x + attended)
        return self.norm2(x + self.ffn(x))


class PDFormerBackbone(nn.Module):
    def __init__(self, nodes, adjacency, history, horizon, hidden, layers, heads, dropout, **_):
        super().__init__()
        if hidden % heads:
            raise ValueError("pdformer hidden width must be divisible by heads")
        self.register_buffer("graph", norm_graph(adjacency))
        self.input = nn.Linear(1, hidden)
        self.node = nn.Parameter(torch.empty(nodes, hidden))
        self.position = nn.Parameter(torch.empty(history, hidden))
        nn.init.xavier_uniform_(self.node)
        nn.init.xavier_uniform_(self.position)
        self.temporal = nn.ModuleList(AttentionBlock(hidden, heads, dropout) for _ in range(layers))
        self.spatial = nn.ModuleList(AttentionBlock(hidden, heads, dropout) for _ in range(layers))
        self.delay = nn.Parameter(torch.zeros(3))
        self.head = Head(hidden, hidden, horizon)

    def prepare(self, batch):
        x = self.input(batch["history_residual"].unsqueeze(-1))
        b, t, n, d = x.shape
        x = x + self.node[None, None] + self.position[None, :, None]
        for temporal, spatial in zip(self.temporal, self.spatial):
            x = temporal(x.permute(0, 2, 1, 3).reshape(b * n, t, d)).reshape(b, n, t, d).permute(0, 2, 1, 3)
            weights = torch.softmax(self.delay, 0)
            delayed = sum(weights[lag] * torch.roll(x, lag, 1) for lag in range(3))
            delayed = torch.einsum("ij,btjf->btif", self.graph, delayed)
            x = spatial((x + delayed).reshape(b * t, n, d)).reshape(b, t, n, d)
        return self.head(x[:, -1], batch["target_profile"])


EXTENDED_BACKBONES = ("lstm", "tcn", "dcrnn", "graph_wavenet", "agcrn", "mtgnn", "d2stgnn", "pdformer")


def build_extended_backbone(name, data, config):
    model = config["model"]
    args = dict(nodes=data.values.shape[1], adjacency=data.adjacency,
                history=int(config["data"]["history"]), horizon=int(config["data"]["horizon"]),
                hidden=int(model.get(name + "_hidden_dim", model["hidden_dim"])),
                layers=int(model.get(name + "_layers", 2)),
                dropout=float(model.get(name + "_dropout", model["dropout"])),
                node_dim=int(model.get(name + "_node_dim", 16)),
                heads=int(model.get(name + "_heads", 4)))
    if name == "lstm":
        return LSTMBackbone(**args)
    if name == "tcn":
        return TCNBackbone(**args)
    if name == "dcrnn":
        return GraphRecurrentBackbone(**args)
    if name == "graph_wavenet":
        return GraphTemporalBackbone(**args)
    if name == "agcrn":
        return GraphRecurrentBackbone(**args, adaptive=True)
    if name == "mtgnn":
        return GraphTemporalBackbone(**args, adaptive=True, inception=True)
    if name == "d2stgnn":
        return D2STGNNBackbone(**args)
    if name == "pdformer":
        return PDFormerBackbone(**args)
    raise ValueError("Unknown extended backbone: " + name)
