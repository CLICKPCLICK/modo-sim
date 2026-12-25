# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Interface for outside world models on the pick-and-place benchmark, and a physics oracle.

A pick-and-place world model is scored by ``modo_sim.bench.pick_place_fidelity`` if it implements
``PickPlaceWorldModelAPI``: two methods that return the 13-number state the success rule reads,

    hand x, y, z (m) | finger opening (m) | cube x, y, z (m) | cube quaternion w, x, y, z | target x, y (m)

(the layout of ``ModoPickPlace-v1``'s state). Score one with

    python -m modo_sim.bench.pick_place_fidelity --world-model my_package.my_module:MyModel --out result.json

A model reads images; ``privileged = True`` models also receive the true context states and are refused
unless ``MODO_ALLOW_PRIVILEGED=1`` is set (as for Push-T), because such results cannot be compared with
image-only models. The target is fixed for an episode, so the benchmark passes its position in ``target``.
"""

from __future__ import annotations

import importlib
import os

import mujoco
import numpy as np


class PickPlaceWorldModelAPI:
    """Base class for an outside pick-and-place world model."""

    name: str = "unnamed"
    context: int = 4          # real frames the model receives before it predicts
    privileged: bool = False  # True: also receives the true context states (not comparable with image models)

    def reset(self, frames: np.ndarray, actions: np.ndarray, target: np.ndarray,
              states: np.ndarray | None = None, sim_state: np.ndarray | None = None) -> np.ndarray:
        """Start an imagined episode.

        ``frames``: (K, 128, 128, 3) uint8 top-camera images, K = ``context``; ``actions``: (K-1, 4) actions in
        [-1, 1] taken between them (hand move x, y, z in cm units, gripper); ``target``: (2,) platform position
        in metres. ``states`` (K, 13) and ``sim_state`` (MuJoCo's integration state at the last context frame)
        are given only to privileged models. Return the 13-number states of the K context frames, (K, 13).
        """
        raise NotImplementedError

    def step(self, action: np.ndarray) -> np.ndarray:
        """Imagine one 40 ms step for an action (4,) in [-1, 1]; return the next 13-number state."""
        raise NotImplementedError


class PickPlaceOracle(PickPlaceWorldModelAPI):
    """Upper reference: MuJoCo itself, started from the full integration state of the last context frame."""

    name = "oracle"
    context = 4
    privileged = True

    def __init__(self, release_width: float | None = None) -> None:
        from modo_sim.env.pick_place import RELEASE_WIDTH, ModoPickPlaceEnv

        self.env = ModoPickPlaceEnv(obs_mode="state",
                                    release_width=RELEASE_WIDTH if release_width is None else release_width)
        self.env.reset(seed=0)

    def reset(self, frames, actions, target, states=None, sim_state=None):
        """Load the true physics state; return the true context states."""
        if sim_state is None or states is None:
            raise ValueError("the oracle needs states and sim_state (it is privileged)")
        m, d = self.env.model, self.env.data
        mujoco.mj_setState(m, d, np.asarray(sim_state, np.float64), mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        return np.asarray(states, np.float32)

    def step(self, action):
        """Step MuJoCo; return the true next state."""
        obs, *_ = self.env.step(np.asarray(action, np.float32))
        return obs["state"]


def full_physics_state(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """MuJoCo's full integration state (physics, controls and solver warm start) as one vector."""
    out = np.zeros(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(model, data, out, mujoco.mjtState.mjSTATE_INTEGRATION)
    return out


def load_pick_place_model(spec: str) -> PickPlaceWorldModelAPI:
    """``oracle`` or ``package.module:ClassName`` -> an instance of the interface."""
    if spec == "oracle":
        return PickPlaceOracle()
    module, _, cls = spec.partition(":")
    if not cls:
        raise ValueError(f"expected 'oracle' or 'package.module:ClassName', got {spec!r}")
    model = getattr(importlib.import_module(module), cls)()
    if not isinstance(model, PickPlaceWorldModelAPI):
        raise TypeError(f"{spec} must subclass modo_sim.bench.pick_place_api.PickPlaceWorldModelAPI")
    if model.privileged and os.environ.get("MODO_ALLOW_PRIVILEGED") != "1":
        raise PermissionError(f"{spec} declares privileged=True; outside world models never receive true states. "
                              "Set MODO_ALLOW_PRIVILEGED=1 only for your own experiments.")
    return model
