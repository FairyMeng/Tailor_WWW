from __future__ import annotations

import math

import torch

from .losses import suffix_mask, tail_threshold


class MetricAccumulator:
    def __init__(self, residual_quantile: float, offset: float):
        self.q = residual_quantile
        self.offset = offset
        self.has_state = False
        self.sums = {key: 0.0 for key in [
            "n", "absolute", "squared", "target", "bias", "nll",
            "tail_n", "tail_absolute", "tail_squared", "tail_bias", "tail_under", "tail_under_count",
            "normal_n", "normal_absolute", "normal_squared", "normal_bias",
            "normal_under_count",
            "state_mass", "tail_state_mass", "uplift", "tail_uplift",
            "normal_state_mass", "state_brier",
            "normal_base_absolute", "normal_base_bias",
        ]}

    @torch.no_grad()
    def update(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        reveal_steps: torch.Tensor,
        score_mask: torch.Tensor | None = None,
    ) -> None:
        observed = suffix_mask(batch["target_mask"], reveal_steps)
        if score_mask is not None:
            observed = observed & score_mask.bool()
        prediction, target = output["mean"], batch["target"]
        error = prediction - target
        self.sums["n"] += observed.sum().item()
        self.sums["absolute"] += error.abs()[observed].sum().item()
        self.sums["squared"] += error.square()[observed].sum().item()
        self.sums["target"] += target[observed].sum().item()
        self.sums["bias"] += error[observed].sum().item()
        if "log_prob" in output:
            self.sums["nll"] += (-output["log_prob"][observed]).sum().item()
        threshold = tail_threshold(batch["target_profile"], self.q, self.offset)
        tail = observed & (target > threshold)
        self.sums["tail_n"] += tail.sum().item()
        self.sums["tail_absolute"] += error.abs()[tail].sum().item()
        self.sums["tail_squared"] += error.square()[tail].sum().item()
        self.sums["tail_bias"] += error[tail].sum().item()
        self.sums["tail_under"] += (-error).clamp_min(0)[tail].sum().item()
        self.sums["tail_under_count"] += (error[tail] < 0).sum().item()
        normal = observed & ~tail
        self.sums["normal_n"] += normal.sum().item()
        self.sums["normal_absolute"] += error.abs()[normal].sum().item()
        self.sums["normal_squared"] += error.square()[normal].sum().item()
        self.sums["normal_bias"] += error[normal].sum().item()
        self.sums["normal_under_count"] += (error[normal] < 0).sum().item()
        if "tail_state_probability" in output:
            self.has_state = True
            state_mass = output["tail_state_probability"]
            uplift = output["mean"] - output["base_mean"]
            base_error = output["base_mean"] - target
            self.sums["state_mass"] += state_mass[observed].sum().item()
            self.sums["tail_state_mass"] += state_mass[tail].sum().item()
            self.sums["normal_state_mass"] += state_mass[normal].sum().item()
            self.sums["state_brier"] += (state_mass[observed] - tail[observed].to(state_mass.dtype)).square().sum().item()
            self.sums["uplift"] += uplift[observed].sum().item()
            self.sums["tail_uplift"] += uplift[tail].sum().item()
            self.sums["normal_base_absolute"] += base_error.abs()[normal].sum().item()
            self.sums["normal_base_bias"] += base_error[normal].sum().item()

    def compute(self) -> dict[str, float]:
        n = max(self.sums["n"], 1)
        tn = max(self.sums["tail_n"], 1)
        nn = max(self.sums["normal_n"], 1)
        result = {
            "MAE": self.sums["absolute"] / n,
            "RMSE": math.sqrt(self.sums["squared"] / n),
            "WAPE": self.sums["absolute"] / max(self.sums["target"], 1e-12),
            "Bias": self.sums["bias"] / n,
            "TailMAE": self.sums["tail_absolute"] / tn,
            "TailRMSE": math.sqrt(self.sums["tail_squared"] / tn),
            "TailBias": self.sums["tail_bias"] / tn,
            "MeanUnder": self.sums["tail_under"] / tn,
            "UnderRate": self.sums["tail_under_count"] / tn,
            "NormalMAE": self.sums["normal_absolute"] / nn,
            "NormalRMSE": math.sqrt(self.sums["normal_squared"] / nn),
            "NormalBias": self.sums["normal_bias"] / nn,
            "NormalUnderRate": self.sums["normal_under_count"] / nn,
            "Count": int(self.sums["n"]),
            "TailCount": int(self.sums["tail_n"]),
            "NormalCount": int(self.sums["normal_n"]),
        }
        if self.sums["nll"]:
            result["NLL"] = self.sums["nll"] / n
        if self.has_state:
            result.update({
                "StateMass": self.sums["state_mass"] / n,
                "TailStateMass": self.sums["tail_state_mass"] / tn,
                "NormalStateMass": self.sums["normal_state_mass"] / nn,
                "StateBrier": self.sums["state_brier"] / n,
                "MeanCorrection": self.sums["uplift"] / n,
                "TailCorrection": self.sums["tail_uplift"] / tn,
                "NormalBaseMAE": self.sums["normal_base_absolute"] / nn,
                "NormalBaseBias": self.sums["normal_base_bias"] / nn,
            })
        return result
