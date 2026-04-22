from __future__ import annotations

import torch
from torch import nn

from adaptive_sparse_mixer.config import ExperimentConfig
from adaptive_sparse_mixer.layers import (
    GatedLinear,
    HardConcreteLinear,
    StructuredGatedLinear,
)

GateLayer = GatedLinear | StructuredGatedLinear | HardConcreteLinear


def make_gated_linear(
    cfg: ExperimentConfig,
    in_features: int,
    out_features: int,
    bias: bool = True,
) -> GateLayer:
    if cfg.gate_type == "unstructured":
        return GatedLinear(in_features, out_features, bias=bias, gate_init=cfg.gate_init)
    if cfg.gate_type == "structured":
        return StructuredGatedLinear(
            in_features, out_features, bias=bias, gate_init=cfg.gate_init
        )
    if cfg.gate_type == "hard_concrete":
        return HardConcreteLinear(
            in_features, out_features, bias=bias, beta=cfg.hard_concrete_beta
        )
    raise ValueError(f"unsupported gate_type: {cfg.gate_type}")


class MixerMlp(nn.Module):
    def __init__(
        self,
        cfg: ExperimentConfig,
        dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            make_gated_linear(cfg, dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            make_gated_linear(cfg, hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MixerBlock(nn.Module):
    def __init__(
        self,
        cfg: ExperimentConfig,
        tokens: int,
        embed_dim: int,
        token_hidden_dim: int,
        channel_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.token_norm = nn.LayerNorm(embed_dim)
        self.token_mlp = MixerMlp(cfg, tokens, token_hidden_dim, dropout)
        self.channel_norm = nn.LayerNorm(embed_dim)
        self.channel_mlp = MixerMlp(cfg, embed_dim, channel_hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token_features = self.token_norm(x).transpose(1, 2)
        x = x + self.token_mlp(token_features).transpose(1, 2)
        x = x + self.channel_mlp(self.channel_norm(x))
        return x


class AdaptiveSparseMixer(nn.Module):
    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        if cfg.image_size % cfg.patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        self.cfg = cfg
        self.patch_size = cfg.patch_size
        self.num_tokens = (cfg.image_size // cfg.patch_size) ** 2
        patch_dim = 3 * cfg.patch_size * cfg.patch_size

        self.patch_projection = make_gated_linear(cfg, patch_dim, cfg.embed_dim)
        self.blocks = nn.ModuleList(
            [
                MixerBlock(
                    cfg=cfg,
                    tokens=self.num_tokens,
                    embed_dim=cfg.embed_dim,
                    token_hidden_dim=cfg.token_hidden_dim,
                    channel_hidden_dim=cfg.channel_hidden_dim,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.depth)
            ]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = make_gated_linear(cfg, cfg.embed_dim, cfg.num_classes)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        patch = self.patch_size
        x = x.reshape(
            batch,
            channels,
            height // patch,
            patch,
            width // patch,
            patch,
        )
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.reshape(batch, self.num_tokens, channels * patch * patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_projection(self.patchify(x))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)

    def gated_layers(self) -> list[GateLayer]:
        return [
            m
            for m in self.modules()
            if isinstance(m, (GatedLinear, StructuredGatedLinear, HardConcreteLinear))
        ]

    def sparsity_penalty(self) -> torch.Tensor:
        penalties = [layer.sparsity_penalty() for layer in self.gated_layers()]
        return torch.stack(penalties).sum()

    def hard_prune_(self, threshold: float) -> None:
        for layer in self.gated_layers():
            layer.hard_prune_(threshold)
