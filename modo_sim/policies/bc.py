# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The behaviour-cloning MLP of ``training/train_bc.py`` (state -> chunk of delta actions)."""

from __future__ import annotations

import torch
from torch import nn


class MLPPolicy(nn.Module):
    obs_mean: torch.Tensor
    obs_std: torch.Tensor
    def __init__(self, obs_dim: int, out_dim: int, hidden: int = 512, layers: int = 3) -> None:
        super().__init__()
        blocks, d = [], obs_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        blocks.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*blocks)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net((obs - self.obs_mean) / self.obs_std)
