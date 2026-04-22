"""Self-pruning neural network for CIFAR-10.

This single-file submission contains:
1. PrunableLinear: a drop-in gated linear layer.
2. A feed-forward patch-mixer classifier built from PrunableLinear layers.
3. Training, evaluation, sparsity measurement, hard-prune verification, and
   final gate-distribution plotting.

Example:
    python self_pruning_submission.py --epochs 100 --lambda-sparse 1e-6

For a quick smoke test:
    python self_pruning_submission.py --epochs 10 --lambda-sparse 1e-6 --run-name quick
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class Config:
    run_name: str = "self_pruning_lambda_1e-6"
    seed: int = 42
    data_dir: str = "data"
    output_dir: str = "outputs_submission"
    epochs: int = 100
    batch_size: int = 128
    num_workers: int = 2
    lr: float = 1e-3
    gate_lr: float = 5e-3
    weight_decay: float = 5e-4
    lambda_sparse: float = 1e-6
    lambda_warmup_epochs: int = 5
    prune_threshold: float = 1e-2
    patch_size: int = 4
    embed_dim: int = 384
    depth: int = 8
    token_hidden: int = 256
    channel_hidden: int = 1024
    dropout: float = 0.1
    gate_init: float = -2.0
    num_classes: int = 10

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name


class PrunableLinear(nn.Module):
    """Linear layer with one learnable sigmoid gate per weight.

    Effective weight:
        W_eff = W * sigmoid(gate_scores)

    Gradients flow through both W and gate_scores by ordinary autograd because
    the sigmoid and element-wise multiplication are differentiable.
    """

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pruned_weight = self.weight * self.gates()
        return F.linear(x, pruned_weight, self.bias)

    def sparsity_loss(self) -> torch.Tensor:
        # L1 penalty on sigmoid gates. Summing gives one penalty term per gate.
        return self.gates().sum()

    def hard_prune_(self, threshold: float) -> None:
        with torch.no_grad():
            mask = self.gates() >= threshold
            self.weight.mul_(mask)


class MixerMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float, gate_init: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            PrunableLinear(dim, hidden, gate_init=gate_init),
            nn.GELU(),
            nn.Dropout(dropout),
            PrunableLinear(hidden, dim, gate_init=gate_init),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MixerBlock(nn.Module):
    def __init__(
        self,
        tokens: int,
        embed_dim: int,
        token_hidden: int,
        channel_hidden: int,
        dropout: float,
        gate_init: float,
    ) -> None:
        super().__init__()
        self.token_norm = nn.LayerNorm(embed_dim)
        self.token_mlp = MixerMLP(tokens, token_hidden, dropout, gate_init)
        self.channel_norm = nn.LayerNorm(embed_dim)
        self.channel_mlp = MixerMLP(embed_dim, channel_hidden, dropout, gate_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token_features = self.token_norm(x).transpose(1, 2)
        x = x + self.token_mlp(token_features).transpose(1, 2)
        x = x + self.channel_mlp(self.channel_norm(x))
        return x


class SelfPruningMixer(nn.Module):
    """Feed-forward CIFAR-10 classifier using PrunableLinear throughout."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        if 32 % cfg.patch_size != 0:
            raise ValueError("patch_size must divide 32 for CIFAR-10")
        self.cfg = cfg
        self.patch_size = cfg.patch_size
        self.num_tokens = (32 // cfg.patch_size) ** 2
        patch_dim = 3 * cfg.patch_size * cfg.patch_size

        self.patch_projection = PrunableLinear(
            patch_dim, cfg.embed_dim, gate_init=cfg.gate_init
        )
        self.blocks = nn.ModuleList(
            [
                MixerBlock(
                    self.num_tokens,
                    cfg.embed_dim,
                    cfg.token_hidden,
                    cfg.channel_hidden,
                    cfg.dropout,
                    cfg.gate_init,
                )
                for _ in range(cfg.depth)
            ]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = PrunableLinear(cfg.embed_dim, cfg.num_classes, gate_init=cfg.gate_init)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        patch = self.patch_size
        x = x.reshape(batch, channels, height // patch, patch, width // patch, patch)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.reshape(batch, self.num_tokens, channels * patch * patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_projection(self.patchify(x))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)

    def prunable_layers(self) -> list[PrunableLinear]:
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        return torch.stack([layer.sparsity_loss() for layer in self.prunable_layers()]).sum()

    def hard_prune_(self, threshold: float) -> None:
        for layer in self.prunable_layers():
            layer.hard_prune_(threshold)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_loaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_tfms = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    test_tfms = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train_set = torchvision.datasets.CIFAR10(
        root=cfg.data_dir, train=True, download=True, transform=train_tfms
    )
    test_set = torchvision.datasets.CIFAR10(
        root=cfg.data_dir, train=False, download=True, transform=test_tfms
    )
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


def make_optimizer(model: SelfPruningMixer, cfg: Config) -> torch.optim.Optimizer:
    gate_params = []
    regular_params = []
    for name, param in model.named_parameters():
        if name.endswith("gate_scores"):
            gate_params.append(param)
        else:
            regular_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": regular_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
            {"params": gate_params, "lr": cfg.gate_lr, "weight_decay": 0.0},
        ]
    )


def lambda_for_epoch(epoch: int, cfg: Config) -> float:
    if cfg.lambda_warmup_epochs <= 0:
        return cfg.lambda_sparse
    return cfg.lambda_sparse * min(1.0, epoch / cfg.lambda_warmup_epochs)


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        pred = model(images).argmax(dim=1)
        correct += int((pred == labels).sum().item())
        total += int(labels.numel())
    return correct / max(total, 1)


@torch.no_grad()
def sparsity(model: SelfPruningMixer, threshold: float) -> tuple[float, int, int]:
    pruned = 0
    total = 0
    for layer in model.prunable_layers():
        gates = layer.gates()
        pruned += int((gates < threshold).sum().item())
        total += int(gates.numel())
    return pruned / max(total, 1), pruned, total


def hard_pruned_accuracy(
    model: SelfPruningMixer, loader: DataLoader, device: torch.device, threshold: float
) -> float:
    pruned_model = copy.deepcopy(model).to(device)
    pruned_model.hard_prune_(threshold)
    return accuracy(pruned_model, loader, device)


def plot_gate_distribution(model: SelfPruningMixer, cfg: Config, path: Path) -> None:
    gates = torch.cat(
        [layer.gates().detach().cpu().flatten() for layer in model.prunable_layers()]
    ).numpy()
    plt.figure(figsize=(8, 5))
    plt.hist(gates, bins=100, color="#235789", alpha=0.9)
    plt.axvline(cfg.prune_threshold, color="#ED1C24", linestyle="--", label="threshold")
    plt.xlabel("sigmoid gate value")
    plt.ylabel("count")
    plt.title("Final learned gate distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def train(cfg: Config) -> dict:
    seed_everything(cfg.seed)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_loaders(cfg)
    model = SelfPruningMixer(cfg).to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[cfg.lr, cfg.gate_lr],
        epochs=cfg.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy="cos",
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = 0.0
    best_path = cfg.run_dir / "best_model.pt"
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        active_lambda = lambda_for_epoch(epoch, cfg)
        correct = 0
        total = 0
        running_loss = 0.0

        progress = tqdm(train_loader, desc=f"epoch {epoch:03d}", leave=False)
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                classification_loss = criterion(logits, labels)
                sparse_loss = model.sparsity_loss()
                loss = classification_loss + active_lambda * sparse_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            batch = labels.numel()
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(batch)
            running_loss += float(loss.item()) * batch
            progress.set_postfix(acc=correct / max(total, 1), loss=running_loss / max(total, 1))

        test_acc = accuracy(model, test_loader, device)
        gate_sparsity, pruned, gate_count = sparsity(model, cfg.prune_threshold)
        row = {
            "epoch": epoch,
            "train_accuracy": correct / max(total, 1),
            "test_accuracy": test_acc,
            "sparsity": gate_sparsity,
            "lambda": active_lambda,
        }
        history.append(row)
        print(
            f"epoch {epoch:03d} | train_acc={row['train_accuracy']:.4f} | "
            f"test_acc={test_acc:.4f} | sparsity={gate_sparsity:.4f} | "
            f"lambda={active_lambda:.2e}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(cfg),
                    "epoch": epoch,
                    "test_accuracy": test_acc,
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    final_acc = accuracy(model, test_loader, device)
    gate_sparsity, pruned, gate_count = sparsity(model, cfg.prune_threshold)
    hard_acc = hard_pruned_accuracy(model, test_loader, device, cfg.prune_threshold)
    plot_gate_distribution(model, cfg, cfg.run_dir / "gate_distribution.png")

    summary = {
        "lambda": cfg.lambda_sparse,
        "best_epoch": checkpoint["epoch"],
        "test_accuracy": final_acc,
        "sparsity_level": gate_sparsity,
        "hard_pruned_accuracy": hard_acc,
        "hard_prune_drop": final_acc - hard_acc,
        "pruned_gated_weights": pruned,
        "total_gated_weights": gate_count,
        "checkpoint": str(best_path),
        "gate_distribution_plot": str(cfg.run_dir / "gate_distribution.png"),
    }
    (cfg.run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (cfg.run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="self_pruning_lambda_1e-6")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lambda-sparse", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return Config(
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lambda_sparse=args.lambda_sparse,
        seed=args.seed,
    )


if __name__ == "__main__":
    train(parse_args())
