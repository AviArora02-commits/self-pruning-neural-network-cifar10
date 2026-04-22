from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_sparse_mixer.config import load_config, save_config
from adaptive_sparse_mixer.data import build_loaders
from adaptive_sparse_mixer.metrics import accuracy, gate_stats, hard_prune_accuracy
from adaptive_sparse_mixer.model import AdaptiveSparseMixer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_optimizer(model: AdaptiveSparseMixer, cfg) -> torch.optim.Optimizer:
    gate_params = []
    regular_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith("gate_scores") or name.endswith("log_alpha"):
            gate_params.append(param)
        else:
            regular_params.append(param)

    return torch.optim.AdamW(
        [
            {
                "params": regular_params,
                "lr": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
            },
            {
                "params": gate_params,
                "lr": cfg.gate_learning_rate,
                "weight_decay": 0.0,
            },
        ]
    )


def sparse_lambda_for_epoch(epoch: int, cfg) -> float:
    if cfg.lambda_warmup_epochs <= 0:
        return cfg.lambda_sparse
    warmup_fraction = min(1.0, epoch / cfg.lambda_warmup_epochs)
    return cfg.lambda_sparse * warmup_fraction


def build_scheduler(optimizer, cfg, steps_per_epoch: int):
    if cfg.scheduler == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[cfg.learning_rate, cfg.gate_learning_rate],
            steps_per_epoch=steps_per_epoch,
            epochs=cfg.epochs,
            pct_start=0.3,
            anneal_strategy="cos",
        )
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    if cfg.scheduler in {"none", ""}:
        return None
    raise ValueError(f"unsupported scheduler: {cfg.scheduler}")


def train_one_epoch(model, loader, optimizer, criterion, cfg, device) -> dict[str, float]:
    model.train()
    loss_total = 0.0
    ce_total = 0.0
    sparse_total = 0.0
    correct = 0
    seen = 0
    active_lambda = sparse_lambda_for_epoch(train_one_epoch.epoch, cfg)
    use_amp = cfg.use_amp and device.type == "cuda"
    scaler = train_one_epoch.scaler
    scheduler = train_one_epoch.scheduler

    progress = tqdm(loader, desc="train", leave=False)
    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            ce_loss = criterion(logits, labels)
            sparse_loss = model.sparsity_penalty()
            loss = ce_loss + active_lambda * sparse_loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None and cfg.scheduler == "onecycle":
            scheduler.step()

        batch = labels.numel()
        loss_total += float(loss.item()) * batch
        ce_total += float(ce_loss.item()) * batch
        sparse_total += float(sparse_loss.item()) * batch
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        seen += int(batch)
        progress.set_postfix(loss=loss_total / max(seen, 1), acc=correct / max(seen, 1))

    return {
        "loss": loss_total / max(seen, 1),
        "cross_entropy": ce_total / max(seen, 1),
        "sparsity_penalty": sparse_total / max(seen, 1),
        "accuracy": correct / max(seen, 1),
        "lambda_sparse": active_lambda,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cifar10_quick.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)

    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, cfg.run_dir / "config.json")

    train_loader, test_loader = build_loaders(cfg)
    model = AdaptiveSparseMixer(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device.type == "cuda"))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    history = []
    best_acc = 0.0
    best_path = cfg.run_dir / "best_model.pt"

    for epoch in range(1, cfg.epochs + 1):
        train_one_epoch.epoch = epoch
        train_one_epoch.scheduler = scheduler
        train_one_epoch.scaler = scaler
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, cfg, device
        )
        test_acc = accuracy(model, test_loader, device)
        stats = gate_stats(model, cfg.gate_threshold)
        if scheduler is not None and cfg.scheduler == "cosine":
            scheduler.step()

        row = {
            "epoch": epoch,
            "train": train_metrics,
            "test_accuracy": test_acc,
            "soft_sparsity": stats.soft_sparsity,
            "threshold_sparsity": stats.threshold_sparsity,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "gate_learning_rate": optimizer.param_groups[1]["lr"],
        }
        history.append(row)
        print(
            f"epoch {epoch:03d} | "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"test_acc={test_acc:.4f} | "
            f"gate_sp={stats.threshold_sparsity:.4f} | "
            f"lambda={train_metrics['lambda_sparse']:.2e}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg.to_dict(),
                    "epoch": epoch,
                    "test_accuracy": test_acc,
                },
                best_path,
            )

        with (cfg.run_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    final_acc = accuracy(model, test_loader, device)
    hard_acc = hard_prune_accuracy(model, test_loader, device, cfg.gate_threshold)
    stats = gate_stats(model, cfg.gate_threshold)

    summary = {
        "run_name": cfg.run_name,
        "seed": cfg.seed,
        "lambda_sparse": cfg.lambda_sparse,
        "best_epoch": checkpoint["epoch"],
        "best_test_accuracy": final_acc,
        "soft_sparsity": stats.soft_sparsity,
        "threshold_sparsity": stats.threshold_sparsity,
        "hard_pruned_accuracy": hard_acc,
        "hard_prune_drop": final_acc - hard_acc,
        "total_gated_weights": stats.total_weights,
        "pruned_gated_weights": stats.pruned_weights,
        "checkpoint": str(best_path),
    }
    with (cfg.run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
