from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class GatedLinear(nn.Module):
    """Dense layer with a learnable sigmoid gate for every weight."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.gate_scores = nn.Parameter(torch.full_like(self.weight, gate_init))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def effective_weight(self) -> torch.Tensor:
        return self.weight * self.gates()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)

    def sparsity_penalty(self) -> torch.Tensor:
        return self.gates().sum()

    def hard_prune_(self, threshold: float) -> None:
        mask = self.gates() >= threshold
        with torch.no_grad():
            self.weight.mul_(mask)


class StructuredGatedLinear(nn.Module):
    """Dense layer with one learnable gate per output neuron."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.gate_scores = nn.Parameter(torch.full((out_features, 1), gate_init))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def effective_weight(self) -> torch.Tensor:
        return self.weight * self.gates()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)

    def sparsity_penalty(self) -> torch.Tensor:
        # Scale by fan-in so structured and unstructured penalties are comparable.
        return self.gates().sum() * self.in_features

    def hard_prune_(self, threshold: float) -> None:
        mask = self.gates() >= threshold
        with torch.no_grad():
            self.weight.mul_(mask)


class HardConcreteLinear(nn.Module):
    """Dense layer with stochastic Hard-Concrete gates for approximate L0 pruning."""

    gamma = -0.1
    zeta = 1.1

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        beta: float = 2.0 / 3.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.beta = beta
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.log_alpha = nn.Parameter(torch.zeros(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def _sample_relaxed_gate(self) -> torch.Tensor:
        if self.training:
            noise = torch.rand_like(self.log_alpha).clamp(1e-6, 1 - 1e-6)
            logistic = torch.log(noise) - torch.log1p(-noise)
            relaxed = torch.sigmoid((logistic + self.log_alpha) / self.beta)
        else:
            relaxed = torch.sigmoid(self.log_alpha)
        stretched = relaxed * (self.zeta - self.gamma) + self.gamma
        return stretched.clamp(0.0, 1.0)

    def gates(self) -> torch.Tensor:
        return self._sample_relaxed_gate()

    def deterministic_gates(self) -> torch.Tensor:
        relaxed = torch.sigmoid(self.log_alpha)
        return (relaxed * (self.zeta - self.gamma) + self.gamma).clamp(0.0, 1.0)

    def effective_weight(self) -> torch.Tensor:
        return self.weight * self.gates()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)

    def sparsity_penalty(self) -> torch.Tensor:
        offset = self.beta * math.log(-self.gamma / self.zeta)
        return torch.sigmoid(self.log_alpha - offset).sum()

    def hard_prune_(self, threshold: float) -> None:
        mask = self.deterministic_gates() >= threshold
        with torch.no_grad():
            self.weight.mul_(mask)
