from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExperimentConfig:
    run_name: str = "cifar10_quick"
    seed: int = 42
    data_dir: str = "data"
    output_dir: str = "outputs"
    device: str = "auto"
    epochs: int = 10
    batch_size: int = 128
    num_workers: int = 2
    learning_rate: float = 1e-3
    gate_learning_rate: float = 5e-3
    weight_decay: float = 5e-4
    lambda_sparse: float = 1e-6
    lambda_warmup_epochs: int = 5
    gate_threshold: float = 1e-2
    gate_type: str = "unstructured"
    hard_concrete_beta: float = 2.0 / 3.0
    scheduler: str = "onecycle"
    use_amp: bool = True
    image_size: int = 32
    patch_size: int = 4
    embed_dim: int = 192
    depth: int = 6
    token_hidden_dim: int = 128
    channel_hidden_dim: int = 384
    dropout: float = 0.1
    gate_init: float = -2.0
    num_classes: int = 10

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return ExperimentConfig(**raw)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
