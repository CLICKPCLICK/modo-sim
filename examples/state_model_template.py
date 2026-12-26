# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Template: score a state-based dynamics model on the [EXPERIMENTAL] state-context track.

Model-based RL dynamics models (PETS, MBPO ensembles, TD-MPC2-style latent models on states) take states, not
images. On the state track, ``reset`` receives the true states of the ``context`` steps before the hand-over;
after that the model only gets delta actions and returns poses, exactly as on the image track. Policies, start
states, metrics and verdicts are the same as on the image track.

A state (11 numbers, as in ModoPushT-v0):
    [pusher_x, pusher_y, pusher_vx, pusher_vy, t_x, t_y, cos(t_yaw), sin(t_yaw), t_vx, t_vy, t_yaw_rate]
A pose (what ``reset`` and ``step`` return) is entries [0, 1, 4, 5, 6, 7] of the state.
A delta action is in [-1, 1]^2; 1.0 moves the pusher target 2 cm. One step is 20 ms.

Replace ``ConstantVelocityModel`` with your model and run it from this folder:

    cd examples
    modo-eval --track quick-state --world-model state_model_template:ConstantVelocityModel

The toy model below moves the pusher by the commanded delta and lets the block keep its last velocity: a weak
lower reference, not a good model.
"""

from __future__ import annotations

import numpy as np

POSE_IDX = [0, 1, 4, 5, 6, 7]
DT = 0.02
ACTION_SCALE = 0.02   # metres per unit delta action


class ConstantVelocityModel:
    """The pusher follows its commands; the block keeps its last velocity."""

    name = "constant_velocity_state_model"
    context = 2
    state_context = True   # required: this model reads states, so it runs on the state track only

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """``states``: (K, 11) true context states. ``frames`` and ``actions`` are given too; ignore them if unused.

        Return the K context poses, (K, 6).
        """
        if states is None:
            raise ValueError("run this model on a state track (modo-eval --track quick-state)")
        s = np.asarray(states, np.float64)
        self.s = s[-1].copy()
        return s[:, POSE_IDX].astype(np.float32)

    def step(self, action: np.ndarray) -> np.ndarray:
        """One 20 ms step for a delta action (2,); return the next pose (6,)."""
        a = np.clip(np.asarray(action, np.float64).reshape(2), -1.0, 1.0)
        s = self.s
        s[0:2] += a * ACTION_SCALE
        s[4:6] += s[8:10] * DT
        yaw = np.arctan2(s[7], s[6]) + s[10] * DT
        s[6], s[7] = np.cos(yaw), np.sin(yaw)
        return s[POSE_IDX].astype(np.float32)
