from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def suffix_mask(target_mask: torch.Tensor, reveal_steps: torch.Tensor) -> torch.Tensor:
    horizon = target_mask.shape[1]
    suffix = torch.arange(horizon, device=target_mask.device)[None, :, None] >= reveal_steps[:, None, None]
    return target_mask.bool() & suffix


def tail_threshold(profile: torch.Tensor, residual_quantile: float, offset: float) -> torch.Tensor:
    value = (profile + offset) * math.exp(residual_quantile) - offset
    return torch.floor(value).clamp_min(0).long()


def negative_binomial_tail_moments(
    weights: torch.Tensor,
    means: torch.Tensor,
    dispersion: torch.Tensor,
    threshold: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact tail probability and expected excess via an NB probability recurrence."""
    means = means.clamp_min(1e-6)
    dispersion = dispersion.clamp_min(1e-4).unsqueeze(-1)
    threshold = threshold.long().clamp_min(0)
    probability = torch.exp(dispersion * (torch.log(dispersion) - torch.log(dispersion + means)))
    cdf = torch.zeros_like(means)
    truncated_first_moment = torch.zeros_like(means)
    max_threshold = int(threshold.max().item())
    ratio = means / (dispersion + means)
    for y in range(max_threshold + 1):
        active = (threshold >= y).to(means.dtype).unsqueeze(-1)
        cdf = cdf + probability * active
        if y:
            truncated_first_moment = truncated_first_moment + y * probability * active
        probability = probability * ((y + dispersion) / (y + 1.0)) * ratio
    component_tail = (1 - cdf).clamp(0, 1)
    component_excess = (means - truncated_first_moment - threshold.unsqueeze(-1) * component_tail).clamp_min(0)
    return (weights * component_tail).sum(-1), (weights * component_excess).sum(-1)


def point_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    residual_quantile: float | None = None,
    config: dict | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    observed = batch["target_mask"].bool()
    if not observed.any():
        loss = output["mean"].sum() * 0
        return loss, {"point": 0.0}
    element = F.smooth_l1_loss(output["mean"], batch["target"], reduction="none")
    peak_weight = float((config or {}).get("training", {}).get("peak_point_weight", 0.0))
    if peak_weight > 0:
        if residual_quantile is None or config is None:
            raise ValueError("Peak-weighted point loss requires a training residual threshold and config")
        threshold = tail_threshold(
            batch["target_profile"], residual_quantile, float(config["data"]["profile_offset"]),
        )
        weights = 1 + peak_weight * (batch["target"] > threshold).to(element.dtype)
        loss = (element[observed] * weights[observed]).sum() / weights[observed].sum().clamp_min(1)
    else:
        loss = element[observed].mean()
    return loss, {"point": float(loss.detach())}


def tailor_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    reveal_steps: torch.Tensor,
    residual_quantile: float,
    config: dict,
) -> tuple[torch.Tensor, dict[str, float]]:
    observed = suffix_mask(batch["target_mask"], reveal_steps)
    if not observed.any():
        return output["mean"].sum() * 0, {"nll": 0.0, "tail": 0.0}
    target = batch["target"]
    nll = -output["log_prob"][observed].mean()
    point = F.smooth_l1_loss(output["mean"][observed], target[observed])
    thresholds_full = tail_threshold(
        batch["target_profile"], residual_quantile, float(config["data"]["profile_offset"])
    )
    event_full = target > thresholds_full

    # The additive decomposition is otherwise non-identifiable: the base head
    # can move downward while the state branch adds the same amount back.  The
    # non-event labels are direct observations of the regime represented by
    # the base component, so use them to keep that component calibrated.
    normal = observed & ~event_full
    base = (
        F.smooth_l1_loss(output["base_mean"][normal], target[normal])
        if normal.any() else output["base_mean"].sum() * 0
    )

    # Supervise the semantic state directly.  The likelihood alone can explain
    # large counts through dispersion while leaving every increase state empty.
    state_probability = output["tail_state_probability"].clamp(1e-5, 1 - 1e-5)
    state_target = event_full[observed].to(target.dtype)
    state_event = -(
        state_target * torch.log(state_probability[observed])
        + (1 - state_target) * torch.log1p(-state_probability[observed])
    ).mean()
    positive = observed & event_full
    tail_point = (
        F.smooth_l1_loss(output["mean"][positive], target[positive])
        if positive.any() else output["mean"].sum() * 0
    )
    state_recall = (
        -torch.log(state_probability[positive]).mean()
        if positive.any() else state_probability.sum() * 0
    )
    negative = observed & ~event_full
    state_rank = state_probability.sum() * 0
    if positive.any() and negative.any():
        positive_score = torch.logit(state_probability[positive])
        negative_score = torch.logit(state_probability[negative])
        rank_samples = int(config["training"].get("state_rank_samples", 256))
        if positive_score.numel() > rank_samples:
            positive_score = positive_score[
                torch.randperm(positive_score.numel(), device=positive_score.device)[:rank_samples]
            ]
        if negative_score.numel() > rank_samples:
            negative_score = negative_score[
                torch.randperm(negative_score.numel(), device=negative_score.device)[:rank_samples]
            ]
        state_rank = F.softplus(
            -(positive_score[:, None] - negative_score[None, :])
        ).mean()
    if positive.any():
        scale_full = batch["target_profile"] + float(config["data"]["profile_offset"])
        needed_uplift = (target - output["base_mean"].detach()).clamp_min(0)
        severity = F.smooth_l1_loss(
            output["conditional_uplift"][positive] / scale_full[positive],
            needed_uplift[positive] / scale_full[positive],
        )
    else:
        severity = output["mean"].sum() * 0

    lambda_tail = float(config["training"]["lambda_tail"])
    lambda_tail_point = float(config["training"].get("lambda_tail_point", 0.0))
    lambda_point = float(config["training"].get("lambda_point", 1.0))
    lambda_base = float(config["training"].get("lambda_base", 0.0))
    lambda_state = float(config["training"].get("lambda_state", 0.25))
    lambda_state_recall = float(config["training"].get("lambda_state_recall", 1.0))
    lambda_state_rank = float(config["training"].get("lambda_state_rank", 0.0))
    lambda_severity = float(config["training"].get("lambda_severity", 0.25))
    tail = output["mean"].sum() * 0
    if lambda_tail > 0:
        flat_indices = observed.flatten().nonzero(as_tuple=False).squeeze(-1)
        sample_count = int(config["training"]["tail_samples"])
        if len(flat_indices) > sample_count:
            choice = torch.randperm(len(flat_indices), device=flat_indices.device)[:sample_count]
            flat_indices = flat_indices[choice]
        states = output["state_weights"].shape[-1]
        weights = output["state_weights"].reshape(-1, states)[flat_indices]
        means = output["component_means"].reshape(-1, states)[flat_indices]
        sampled_target = target.flatten()[flat_indices]
        profile = batch["target_profile"].flatten()[flat_indices]
        thresholds = tail_threshold(profile, residual_quantile, float(config["data"]["profile_offset"]))
        repeats = batch["target"].shape[0] * batch["target"].shape[1]
        dispersion = output["dispersion"].repeat(repeats)[flat_indices]
        probability, _ = negative_binomial_tail_moments(weights, means, dispersion, thresholds)
        event = (sampled_target > thresholds).to(sampled_target.dtype)
        tail = (probability - event).square().mean()
    state_objective = (
        state_event + lambda_state_recall * state_recall
        + lambda_state_rank * state_rank
    )
    total = (
        nll + lambda_point * point + lambda_tail_point * tail_point
        + lambda_base * base + lambda_tail * tail
        + lambda_state * state_objective + lambda_severity * severity
    )
    return total, {
        "nll": float(nll.detach()),
        "point": float(point.detach()),
        "tail_point": float(tail_point.detach()),
        "base": float(base.detach()),
        "tail": float(tail.detach()),
        "state": float(state_event.detach()),
        "state_recall": float(state_recall.detach()),
        "state_rank": float(state_rank.detach()),
        "severity": float(severity.detach()),
    }
