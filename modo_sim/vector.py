# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Vectorized (batched) Modo environments.

Run many ModoPushT-v0 copies at once, for faster RL training and data collection::

    import modo_sim
    envs = modo_sim.make_vec(num_envs=8, obs_mode="state")
    obs, info = envs.reset(seed=0)
    obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
    envs.close()

``vectorization_mode="async"`` runs each copy in its own process (uses all CPU
cores). On Windows and macOS, call it from inside ``if __name__ == "__main__":``.
``"sync"`` runs the copies one after another in this process (no subprocesses).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym

import modo_sim.env  # noqa: F401  # Registers "ModoPushT-v0"


def make_vec(
    num_envs: int = 8,
    vectorization_mode: str = "async",
    env_id: str = "ModoPushT-v0",
    **env_kwargs: Any,
) -> gym.vector.VectorEnv:
    """Create ``num_envs`` copies of a Modo environment behind one batched API.

    Extra keyword arguments (``obs_mode``, ``success_coverage``, ``max_episode_steps``,
    ...) go to every copy. Finished copies reset themselves automatically.
    """
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}.")
    if vectorization_mode not in ("async", "sync"):
        raise ValueError(f"vectorization_mode must be 'async' or 'sync', got {vectorization_mode!r}.")
    vector_kwargs: dict[str, Any] = {}
    if vectorization_mode == "async":
        # "spawn" gives each worker a fresh process: forked workers can deadlock in
        # OpenGL/EGL rendering. It is already the default on Windows and macOS.
        vector_kwargs["context"] = "spawn"
    return gym.make_vec(
        env_id,
        num_envs=num_envs,
        vectorization_mode=vectorization_mode,
        vector_kwargs=vector_kwargs,
        **env_kwargs,
    )


__all__ = ["make_vec"]
