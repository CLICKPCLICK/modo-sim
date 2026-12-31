# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ModoPushTGoal-v0: Push-T with a random target pose drawn from the reset seed.

In the other push tasks the target sits at the table centre with zero yaw, so a policy or a world model can
learn the goal by heart. Here every reset also draws the target: its centre uniformly within
``goal_range`` (default +-0.12 m) of the table centre and its yaw uniformly in [-pi, pi). The draw is repeated
(up to 50 times) while the block already covers more than ``max_start_coverage`` of it, so episodes do not
start nearly solved. The target is drawn in the camera image as usual, and ``info["target_pose"]`` gives
``(x, y, yaw)`` in metres and radians. Spaces, reward and success rule are Push-T's; the 11-number state is
unchanged, so a state-based policy must get the goal from ``info`` or the image.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from modo_sim.env.base_env import ModoPushTEnv


class ModoPushTGoalEnv(ModoPushTEnv):
    """Push-T with the target position and yaw drawn at every reset."""

    def __init__(self, goal_range: float = 0.12, max_start_coverage: float = 0.3, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.goal_range = float(goal_range)
        self.max_start_coverage = float(max_start_coverage)

    def _set_target(self, xy: np.ndarray, yaw: float) -> None:
        b = self.backend
        mid = b._target_mocap_id
        b.data.mocap_pos[mid][:2] = xy
        b.data.mocap_quat[mid] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        mujoco.mj_forward(b.model, b.data)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start an episode from the start state set by ``seed``; returns ``(observation, info)``."""
        super().reset(seed=seed, options=options)
        rng = np.random.default_rng(int(self.np_random.integers(0, 2**31 - 1)))
        for _ in range(50):
            xy = rng.uniform(-self.goal_range, self.goal_range, 2)
            yaw = float(rng.uniform(-np.pi, np.pi))
            self._set_target(xy, yaw)
            coverage, _ = self.backend.coverage_metrics()
            if coverage <= self.max_start_coverage:
                break
        self._last_rgb = None
        obs = self._get_obs()
        _, _, info = self._compute_metrics_and_reward()
        return obs, info

    def _compute_metrics_and_reward(self) -> tuple[float, bool, dict[str, Any]]:
        reward, terminated, info = super()._compute_metrics_and_reward()
        xy, yaw = self.backend.get_target_pose()
        info["target_pose"] = np.array([xy[0], xy[1], yaw], dtype=np.float32)
        return reward, terminated, info
