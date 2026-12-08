# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Gymnasium environments and registration for Modo."""

from gymnasium.envs.registration import register, registry

from modo_sim.env.base_env import ModoEnv, ModoPushTEnv
from modo_sim.env.rpc_server import ModoRPCServer, RPCConfig

if "ModoPushT-v0" not in registry:
    register(
        id="ModoPushT-v0",
        entry_point="modo_sim.env.base_env:ModoPushTEnv",
        max_episode_steps=700,
    )

__all__ = [
    "ModoEnv",
    "ModoPushTEnv",
    "ModoRPCServer",
    "RPCConfig",
]
