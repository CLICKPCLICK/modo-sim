# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Experimental and placeholder interfaces, kept out of the stable API.

``ConsistencyWorldModel`` is a placeholder whose methods raise ``NotImplementedError``, and the
``WorldModelConfig`` here configures it only; the working world model is
``modo_sim.neural.world_model.ModoWorldModel`` with its own ``WorldModelConfig``. These names used to be
exported from ``modo_sim`` and ``modo_sim.neural``; importing them from there still works for one release,
with a ``DeprecationWarning``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from modo_sim.physics.mujoco_backend import PoseDict


@dataclass
class WorldModelConfig:
    """Configuration for latent consistency world models paired with MuJoCo physics."""

    latent_dim: int = 256
    obs_shape: tuple[int, int, int] = (128, 128, 3)
    action_dim: int = 2
    num_denoising_steps: int = 2
    dt: float = 0.02
    device: str = "cpu"


class BaseWorldModel(ABC):
    """Abstract interface for learned world models coupled to Modo environments."""

    def __init__(self, config: WorldModelConfig | None = None) -> None:
        self.config = config or WorldModelConfig()

    @abstractmethod
    def encode(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Encode an environment observation dict into a latent state vector."""

    @abstractmethod
    def predict_next(
        self,
        latent: np.ndarray,
        action: np.ndarray,
        poses: PoseDict | None = None,
    ) -> dict[str, Any]:
        """Predict next latent state and optional auxiliary pose/reward estimates."""

    def sync_from_physics(self, poses: PoseDict, proprio: np.ndarray) -> None:
        """Optional hybrid-correction hook anchoring latent rollouts to MuJoCo state."""


class ConsistencyWorldModel(BaseWorldModel):
    """Placeholder interface for a future consistency world model. Not implemented: both methods raise
    ``NotImplementedError``. The working model is ``ModoWorldModel`` (World Model v0)."""

    def encode(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        raise NotImplementedError(
            "ConsistencyWorldModel is a Phase-2 neural stub. "
            "Load a trained checkpoint to encode RGB/state observations into latents."
        )

    def predict_next(
        self,
        latent: np.ndarray,
        action: np.ndarray,
        poses: PoseDict | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError(
            "ConsistencyWorldModel is a Phase-2 neural stub. "
            "Run Phase-1 MuJoCo rollouts to collect training trajectories."
        )


__all__ = ["BaseWorldModel", "ConsistencyWorldModel", "WorldModelConfig"]
