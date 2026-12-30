# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A tiny outside plugin: a world model that never moves and Push-T under another id (issue #481)."""

from __future__ import annotations

import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI
from modo_sim.env.base_env import ModoPushTEnv


class StillWorld(WorldModelAPI):
    """Keeps the last context state: the smallest model that passes the benchmark's interface check."""

    name = "example-still"
    context = 1

    def reset(self, frames, actions, states=None):
        self._s = np.zeros(6, np.float32) if states is None else np.asarray(states[-1], np.float32)
        return self._s

    def step(self, action):
        return self._s


class ExamplePushT(ModoPushTEnv):
    """Modo's Push-T, registered by the plugin under its own id."""
