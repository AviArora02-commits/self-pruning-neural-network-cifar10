from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from adaptive_sparse_mixer.model import AdaptiveSparseMixer


@dataclass(slots=True)
class GateStats:
    total_weights: int
    pruned_weights: int
    soft_sparsity: float
    threshold_sparsity: float


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += int(labels.numel())
    return correct / max(total, 1)


@torch.no_grad()
def gate_stats(model: AdaptiveSparseMixer, threshold: float) -> GateStats:
    total = 0
    pruned = 0
    gate_sum = 0.0
    for layer in model.gated_layers():
        gates = layer.gates()
        total += gates.numel()
        pruned += int((gates < threshold).sum().item())
        gate_sum += float(gates.sum().item())
    return GateStats(
        total_weights=total,
        pruned_weights=pruned,
        soft_sparsity=1.0 - gate_sum / max(total, 1),
        threshold_sparsity=pruned / max(total, 1),
    )


def hard_prune_accuracy(
    model: AdaptiveSparseMixer,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
) -> float:
    pruned = copy.deepcopy(model).to(device)
    pruned.hard_prune_(threshold)
    return accuracy(pruned, loader, device)
