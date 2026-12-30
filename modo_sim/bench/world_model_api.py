# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The interface a world model implements to be scored by the Modo Fidelity Benchmark.

A world model only has to do two things:

* ``reset(frames, actions, states=None)``: receive the first ``context`` real frames of
  an episode (uint8, ``(K, 128, 128, 3)``) and the ``K - 1`` actions taken between them,
  and return the pose it reads from each frame, ``(K, 6)``;
* ``step(action)``: imagine one 20 ms control step for a delta action and return the
  new pose, ``(6,)``.

A pose is ``[pusher_x, pusher_y, t_x, t_y, cos(t_yaw), sin(t_yaw)]`` in metres, i.e.
entries ``[0, 1, 4, 5, 6, 7]`` of the ModoPushT-v0 state. Actions are ModoPushT-v0
*delta* actions in ``[-1, 1]^2`` (1.0 = 2 cm). The benchmark converts every policy's
position actions to delta actions using the pusher position the world model reports,
so a world model never sees the true state unless it declares ``privileged = True``
(only the physics oracle does, as an upper bound).

How the model produces poses is up to it: a pixel model can decode frames and run a
pose estimator, a latent model can use a probe (as Modo's own World Model v0 does).

Use your own model from the command line with ``--world-model my_package.my_module:MyModel``
(the class is constructed with no arguments) or ``--world-model path/to/wm.pt`` for a
Modo World Model v0 checkpoint. ``oracle`` and ``frozen`` select the two reference models.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import cast

import mujoco
import numpy as np
import torch

POSE_IDX = [0, 1, 4, 5, 6, 7]

# the stable public API (docs/api.md); a change here needs a changelog entry
__all__ = ["POSE_IDX", "ArmPhysicsOracle", "FrameModel", "FrozenWorld", "ModoWorldModelV0", "NoisyVelocityOracle",
           "PartVelocityOracle", "PhysicsOracle", "ReadoutOracle", "StateContext", "WorldModelAPI",
           "import_model_module", "load_world_model"]


class WorldModelAPI:
    """Base class. Subclass it, set ``name`` and ``context``, implement ``reset`` and ``step``."""

    name = "world_model"
    context = 2          # number of real frames given to reset()
    privileged = False   # True: reset() also receives the true 11-D states (oracles only)
    # Optional: a model that predicts velocities sets ``predicts_velocity = True`` and implements ``velocity()``
    # (and ``velocity_batch()`` if it has a native batched interface): after each step, 5 numbers, pusher vx, vy,
    # block vx, vy (m/s) and yaw rate (rad/s). Policies inside imagination then read those velocities instead of an
    # estimate from the predicted poses (whatever ``--velocity`` says), the result's summary records
    # ``velocity_source: "model"``, and ``modo_sim.bench.check`` validates them. See docs/benchmark/submit.md.
    predicts_velocity = False

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """Start an imagined episode from the first ``context`` real observations.

        ``frames``: (K, 128, 128, 3) uint8 overhead camera images, K = ``context``.
        ``actions``: (K-1, 2) delta actions executed between those frames, in [-1, 1] (1.0 = 2 cm).
        ``states``: (K, 11) true states, given only when ``privileged`` is True.
        Returns the poses of the K context frames, (K, 6): pusher x, y, block x, y (metres) and the
        cosine and sine of the block's yaw.
        """
        raise NotImplementedError

    def step(self, action: np.ndarray) -> np.ndarray:
        """Imagine one 20 ms step for a delta action (2,) in [-1, 1]; return the next pose (6,) as in ``reset``."""
        raise NotImplementedError

    # Optional batched interface: many episodes at once, with a leading batch dimension.
    # ``batched = True`` tells ``fidelity.py --batch`` that the model implements it natively.
    # The fallback below keeps one independent copy of the model per episode, so any model
    # works with it unchanged (it is correct, not faster).
    batched = False

    def reset_batch(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """frames (B, K, 128, 128, 3), actions (B, K-1, 2), states (B, K, 11) or None -> poses (B, K, 6)."""
        import copy

        self._episodes = None
        self._episodes = [copy.deepcopy(self) for _ in range(len(frames))]
        return np.stack([m.reset(frames[b], actions[b], None if states is None else states[b])
                         for b, m in enumerate(self._episodes)])

    def step_batch(self, actions: np.ndarray) -> np.ndarray:
        """actions (B, 2) -> poses (B, 6)."""
        episodes = cast("list[WorldModelAPI]", self._episodes)   # set by reset_batch
        return np.stack([m.step(a) for m, a in zip(episodes, actions)])

    def velocity(self) -> np.ndarray:
        """Predicted velocities (5,) after the last ``step``: pusher vx, vy, block vx, vy (m/s), yaw rate (rad/s)."""
        raise NotImplementedError

    def velocity_batch(self) -> np.ndarray:
        """Batched ``velocity``: (B, 5), one row per episode of the fallback batch."""
        episodes = cast("list[WorldModelAPI]", self._episodes)
        return np.stack([m.velocity() for m in episodes])

    def full_state(self) -> np.ndarray:
        """The true 11-D state after the last ``step``; needed only when ``true_velocity`` is True (oracles)."""
        raise NotImplementedError

    def full_state_batch(self) -> np.ndarray:
        """Batched ``full_state``: (B, 11), one row per episode of the fallback batch."""
        episodes = cast("list[WorldModelAPI]", self._episodes)
        return np.stack([m.full_state() for m in episodes])


class ModoWorldModelV0(WorldModelAPI):
    """Adapter for checkpoints of ``modo_sim.neural.world_model.ModoWorldModel``."""

    def __init__(self, path: str | Path, device: str = "cpu") -> None:
        from modo_sim.neural.world_model import ModoWorldModel

        self.name = Path(path).stem
        self.wm = ModoWorldModel.load(path, device)
        self.context = self.wm.cfg.context
        self.device = device
        # A checkpoint with a velocity head gives policies its predicted velocities (issue #101).
        self.predicts_velocity = bool(getattr(self.wm.cfg, "velocity_head", False))

    @torch.no_grad()
    def velocity(self) -> np.ndarray:
        """Predicted velocities (5,) at the newest step: pusher vx, vy, T vx, vy, yaw rate."""
        return self.wm.read_velocity(self.z[0, -1]).cpu().numpy()

    @torch.no_grad()
    def velocity_batch(self) -> np.ndarray:
        """Batched ``velocity``: (B, 5)."""
        return self.wm.read_velocity(self.zb[:, -1]).cpu().numpy()

    @torch.no_grad()
    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6)."""
        from modo_sim.neural.world_model import preprocess_frames, to_tensor

        K = self.context
        self.z = self.wm.encoder(to_tensor(preprocess_frames(frames[:K], 64)).to(self.device))[None]
        self.acts = [np.asarray(a, np.float32) for a in actions[: K - 1]]
        return self.wm.read_pose(self.z[0]).cpu().numpy()

    @torch.no_grad()
    def step(self, action: np.ndarray) -> np.ndarray:
        """See ``WorldModelAPI.step``: one delta action (2,) -> next pose (6,)."""
        K = self.context
        a = torch.from_numpy(np.stack(self.acts[-(K - 1):] + [np.asarray(action, np.float32)]))[None].to(self.device)
        z_next = self.wm.dynamics(self.z[:, -K:], a)
        self.z = torch.cat([self.z, z_next[:, None]], 1)[:, -K:]
        self.acts.append(np.asarray(action, np.float32))
        return self.wm.read_pose(z_next[0]).cpu().numpy()

    batched = True

    @torch.no_grad()
    def reset_batch(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """Batched ``reset``: frames (B, K, 128, 128, 3), actions (B, K-1, 2) -> poses (B, K, 6)."""
        from modo_sim.neural.world_model import preprocess_frames, to_tensor

        K, B = self.context, len(frames)
        x = to_tensor(preprocess_frames(np.asarray(frames)[:, :K].reshape(B * K, *np.shape(frames)[2:]), 64)).to(self.device)
        z = self.wm.encoder(x)
        self.zb = z.reshape(B, K, *z.shape[1:])
        self.actsb = torch.from_numpy(np.asarray(actions, np.float32).reshape(B, K - 1, 2)).to(self.device)
        return self.wm.read_pose(self.zb).cpu().numpy()

    @torch.no_grad()
    def step_batch(self, actions: np.ndarray) -> np.ndarray:
        """Batched ``step``: actions (B, 2) -> poses (B, 6)."""
        K = self.context
        a_new = torch.from_numpy(np.asarray(actions, np.float32))[:, None].to(self.device)
        a = torch.cat([self.actsb, a_new], 1)[:, -K:]
        z_next = self.wm.dynamics(self.zb[:, -K:], a)
        self.zb = torch.cat([self.zb, z_next[:, None]], 1)[:, -K:]
        self.actsb = a[:, 1:]
        return self.wm.read_pose(z_next).cpu().numpy()


class PhysicsOracle(WorldModelAPI):
    """Upper bound: MuJoCo itself, started from the true state of the last context frame.

    It should agree with ground truth almost perfectly; any residual disagreement measures
    the benchmark's own noise (actuator state not carried over, delta-action clipping).
    """

    name = "oracle_physics"
    privileged = True

    def __init__(self, xml_path=None, true_velocity: bool = False) -> None:
        from modo_sim.physics.mujoco_backend import MujocoBackend

        self.b = MujocoBackend(xml_path=xml_path)
        # true_velocity: policies inside the oracle see the simulator's own velocities instead of velocities
        # estimated from consecutive poses (the only thing a learned world model can give them).
        self.true_velocity = bool(true_velocity)
        if self.true_velocity:
            self.name = "oracle_physics_true_velocity"

    def full_state(self) -> np.ndarray:
        """The 11-D state (pusher x, y, vx, vy; T x, y, cos, sin, vx, vy, w) of the oracle's simulator."""
        d, q, v = self.b.data, self.b._qpos_idx, self.b._dof_idx
        yaw = d.qpos[q["t_yaw"]]
        return np.array([d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]], d.qvel[v["pusher_x"]], d.qvel[v["pusher_y"]],
                         d.qpos[q["t_x"]], d.qpos[q["t_y"]], np.cos(yaw), np.sin(yaw),
                         d.qvel[v["t_x"]], d.qvel[v["t_y"]], d.qvel[v["t_yaw"]]], np.float32)

    def _pose(self):
        d, q = self.b.data, self.b._qpos_idx
        yaw = d.qpos[q["t_yaw"]]
        return np.array([d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]], d.qpos[q["t_x"]], d.qpos[q["t_y"]],
                         np.cos(yaw), np.sin(yaw)], np.float32)

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6)."""
        if states is None:
            raise ValueError("PhysicsOracle needs the true states (privileged=True).")
        b, d, q, v = self.b, self.b.data, self.b._qpos_idx, self.b._dof_idx
        mujoco.mj_resetData(b.model, d)
        s = np.asarray(states[self.context - 1], np.float64)
        d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = s[0], s[1]
        d.qvel[v["pusher_x"]], d.qvel[v["pusher_y"]] = s[2], s[3]
        d.qpos[q["t_x"]], d.qpos[q["t_y"]], d.qpos[q["t_yaw"]] = s[4], s[5], np.arctan2(s[7], s[6])
        d.qvel[v["t_x"]], d.qvel[v["t_y"]], d.qvel[v["t_yaw"]] = s[8], s[9], s[10]
        d.ctrl[0], d.ctrl[1] = s[0], s[1]
        mujoco.mj_forward(b.model, d)
        return np.asarray(states[: self.context], np.float32)[:, POSE_IDX]

    def step(self, action: np.ndarray) -> np.ndarray:
        """See ``WorldModelAPI.step``: one delta action (2,) -> next pose (6,)."""
        self.b.step(action, mode="delta")
        return self._pose()


class NoisyVelocityOracle(PhysicsOracle):
    """Physics oracle whose policies see the true velocities plus white noise of finite-difference size.

    Finite-difference velocities (what ``oracle`` gives the policies) err in two ways: by how much, and in a
    pattern, since a difference over the last 20 ms lags the true velocity. This oracle keeps the size and
    removes the pattern: after each step it reports the simulator's velocities plus independent Gaussian noise
    whose standard deviation per component is the root mean square of the finite-difference error measured in
    physics on training seeds (``modo_sim/bench/fd_velocity_error.json``, ``benchmarks/fd_velocity_error.py``).
    ``scale`` multiplies that size. The noise is drawn from a generator seeded by the episode's start state, so
    a run is reproducible. Its verdicts, set against ``oracle`` and ``oracle-true-velocity``, show whether the
    verdict loss with finite differences comes from the size of the velocity error or from its form.
    """

    predicts_velocity = True

    def __init__(self, xml_path=None, scale: float = 1.0) -> None:
        super().__init__(xml_path)
        err = json.loads((Path(__file__).with_name("fd_velocity_error.json")).read_text())["components"]
        self.sigma = float(scale) * np.array([err[k]["rms"] for k in
                                              ("pusher_vx", "pusher_vy", "block_vx", "block_vy", "block_w")])
        self.scale = float(scale)
        self.name = "oracle_physics_noisy_velocity" + ("" if self.scale == 1.0 else f"_x{self.scale:g}")
        self._rng = np.random.default_rng(0)

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        out = super().reset(frames, actions, states)   # raises without the true states
        assert states is not None
        key = np.asarray(states[self.context - 1], np.float64).tobytes()
        self._rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        return out

    def velocity(self) -> np.ndarray:
        """Pusher vx, vy, block vx, vy (m/s), yaw rate (rad/s): the simulator's, plus the matched noise."""
        st = self.full_state()
        true_v = np.array([st[2], st[3], st[8], st[9], st[10]], np.float64)
        return (true_v + self._rng.normal(0.0, self.sigma)).astype(np.float32)


class PartVelocityOracle(PhysicsOracle):
    """Physics oracle whose policies see true velocities for one part and finite differences for the other.

    The velocity channel has two parts: the pusher's velocity and the block's (vx, vy and yaw rate). ``part``
    says which get the simulator's own velocities: ``none`` (both finite differences, as ``oracle``), ``pusher``,
    ``block`` or ``both`` (as ``oracle-true-velocity``). The finite-difference part is computed exactly as the
    benchmark does for ``oracle``, from the last two poses over one control step. All four settings run through
    this one code path, so the 2 x 2 comparison of issue #374 differs in nothing but the velocities.
    """

    predicts_velocity = True
    PARTS = ("none", "pusher", "block", "both")

    def __init__(self, xml_path=None, part: str = "both") -> None:
        if part not in self.PARTS:
            raise ValueError(f"unknown velocity part {part!r}; choose from {', '.join(self.PARTS)}")
        super().__init__(xml_path)
        self.part = part
        self.name = f"oracle_physics_velocity_{part}"
        self._prev: np.ndarray | None = None
        self._last: np.ndarray | None = None

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        out = super().reset(frames, actions, states)
        self._prev, self._last = None, np.asarray(out[-1], np.float32)
        return out

    def step(self, action: np.ndarray) -> np.ndarray:
        pose = super().step(action)
        self._prev, self._last = self._last, pose
        return pose

    def velocity(self) -> np.ndarray:
        """Pusher vx, vy, block vx, vy (m/s), yaw rate (rad/s): true for ``part``, finite differences otherwise."""
        from modo_sim.neural.world_model import pose_to_state

        if self._prev is None or self._last is None:
            raise RuntimeError("velocity() is defined after the first step")
        st = self.full_state()
        true_v = np.array([st[2], st[3], st[8], st[9], st[10]], np.float32)
        fd = pose_to_state(np.stack([self._prev, self._last]), self.b.dt * 10)[-1][[2, 3, 8, 9, 10]]
        out = fd.astype(np.float32).copy()
        if self.part in ("pusher", "both"):
            out[0:2] = true_v[0:2]
        if self.part in ("block", "both"):
            out[2:5] = true_v[2:5]
        return out


class ArmPhysicsOracle(PhysicsOracle):
    """Physics oracle of ``ModoArmPushT-v0`` [EXPERIMENTAL]: the arm task's own simulator, inverse kinematics included.

    The 11-D state does not hold the arm's joints, so when the first context frame is an episode's start (all
    velocities zero, as after ``reset``) the oracle rebuilds the start exactly as ``ModoArmPushTEnv.reset`` does
    (block and tool from that state, arm joints by the same inverse kinematics) and replays the context actions.
    A later hand-over starts from the last context state with the arm placed by inverse kinematics at rest,
    which is close but not exact.
    """

    name = "oracle_physics_arm"

    def __init__(self, true_velocity: bool = False) -> None:
        from modo_sim.env.arm_push_t import ModoArmPushTEnv

        self.env = ModoArmPushTEnv(obs_mode="state", action_mode="delta")   # as gym.make, without the wrappers
        self.env.reset(seed=0)
        self.b = self.env.backend
        self.true_velocity = bool(true_velocity)
        if self.true_velocity:
            self.name = "oracle_physics_arm_true_velocity"

    def _place(self, s: np.ndarray, velocities: bool) -> None:
        from modo_sim.env.arm_push_t import HOME

        e, b, d, q, v = self.env, self.b, self.b.data, self.b._qpos_idx, self.b._dof_idx
        e.reset(seed=0)
        d.qvel[:] = 0.0
        d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = s[0], s[1]
        d.qpos[q["t_x"]], d.qpos[q["t_y"]], d.qpos[q["t_yaw"]] = s[4], s[5], np.arctan2(s[7], s[6])
        if velocities:
            d.qvel[v["pusher_x"]], d.qvel[v["pusher_y"]] = s[2], s[3]
            d.qvel[v["t_x"]], d.qvel[v["t_y"]], d.qvel[v["t_yaw"]] = s[8], s[9], s[10]
        mujoco.mj_forward(b.model, d)
        target = e._tool_xy()
        qa = e.solve_ik(target, HOME, iterations=60)       # as in ModoArmPushTEnv.reset
        d.qpos[e._qadr] = qa
        d.qpos[e._roll_adr] = 0.0
        d.ctrl[e._act] = np.append(qa, 0.0)
        mujoco.mj_forward(b.model, d)
        d.ctrl[0], d.ctrl[1] = target

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6)."""
        if states is None:
            raise ValueError("ArmPhysicsOracle needs the true states (privileged=True).")
        states = np.asarray(states, np.float64)
        if np.allclose(states[0][[2, 3, 8, 9, 10]], 0.0):          # an episode's start: rebuild it and replay
            self._place(states[0], velocities=False)
            for a in np.asarray(actions, np.float32).reshape(-1, 2)[: self.context - 1]:
                self.env.step(a)
        else:
            self._place(states[self.context - 1], velocities=True)
        return np.asarray(states[: self.context], np.float32)[:, POSE_IDX]

    def step(self, action: np.ndarray) -> np.ndarray:
        """See ``WorldModelAPI.step``: one delta action (2,) -> next pose (6,)."""
        self.env.step(np.asarray(action, np.float32).reshape(2))
        return self._pose()


class FrozenWorld(WorldModelAPI):
    """Lower bound: the pusher follows its commands but the T-block never moves."""

    name = "frozen_world"
    privileged = True  # reads the true poses of the context frames only, nothing afterwards

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6)."""
        if states is None:
            raise ValueError("FrozenWorld needs the context states (privileged=True).")
        from modo_sim.physics.mujoco_backend import ACTION_SCALE, WORKSPACE_LIMIT

        self.scale, self.limit = ACTION_SCALE, WORKSPACE_LIMIT  # same as the simulator's pusher
        self.pose = np.asarray(states[self.context - 1], np.float32)[POSE_IDX].copy()
        return np.asarray(states[: self.context], np.float32)[:, POSE_IDX]

    def step(self, action: np.ndarray) -> np.ndarray:
        """See ``WorldModelAPI.step``: one delta action (2,) -> next pose (6,)."""
        self.pose[:2] = np.clip(self.pose[:2] + np.asarray(action, np.float32) * self.scale,
                                -self.limit, self.limit)
        return self.pose.copy()


class FrameModel(WorldModelAPI):
    """Scores a world model that predicts images instead of poses (Push-T only).

    ``predictor`` needs ``reset(frames, actions)`` (the same context as ``WorldModelAPI.reset``) and
    ``step(action) -> (128, 128, 3) uint8 frame``, plus ``context`` and ``name``. Every frame, real or
    imagined, is read with the standard pose reader (``modo_sim.bench.pose_reader``), so all image models are
    read the same way; the ``oracle-readout`` reference shows the reader's own error on true frames.
    """

    def __init__(self, predictor) -> None:
        self.p = predictor
        self.context = int(getattr(predictor, "context", 2))
        self.name = f"frames:{getattr(predictor, 'name', type(predictor).__name__)}"
        self.prev: np.ndarray | None = None

    def _read(self, frame: np.ndarray) -> np.ndarray:
        from modo_sim.bench.pose_reader import read_pose

        pose = read_pose(np.asarray(frame, np.uint8), self.prev)
        self.prev = pose
        return pose

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """See ``WorldModelAPI.reset``: the context poses are read from the real context frames."""
        self.prev = None
        self.p.reset(frames, actions)
        return np.stack([self._read(f) for f in frames])

    def step(self, action: np.ndarray) -> np.ndarray:
        """See ``WorldModelAPI.step``: the predicted frame is read with the standard pose reader."""
        return self._read(self.p.step(action))


class ReadoutOracle(PhysicsOracle):
    """Physics oracle seen through the standard pose reader: MuJoCo frames, read like any image model's.

    Its distance from the plain oracle is the error the reader adds, the floor for ``FrameModel`` scores.
    """

    name = "oracle_readout"

    def __init__(self, xml_path=None) -> None:
        super().__init__(xml_path)
        self.prev: np.ndarray | None = None

    def _read(self, frame: np.ndarray) -> np.ndarray:
        from modo_sim.bench.pose_reader import read_pose

        pose = read_pose(frame, self.prev)
        self.prev = pose
        return pose

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """See ``WorldModelAPI.reset``: the simulator starts from the true state; poses are read from frames."""
        super().reset(frames, actions, states)
        self.prev = None
        return np.stack([self._read(f) for f in frames])

    def step(self, action: np.ndarray) -> np.ndarray:
        """See ``WorldModelAPI.step``: one physics step, then the rendered frame is read."""
        self.b.step(action, mode="delta")
        return self._read(self.b.render_rgb())


def import_model_module(name: str):
    """``importlib.import_module(name)``, also finding modules in the current working folder.

    ``python -m modo_sim.cli`` has the working folder on ``sys.path`` but the ``modo-eval`` console script does
    not, so a ``package.module:Class`` next to the user (for example ``benchmarks.external...`` in a checkout)
    would only import one way. The folder is appended (lowest priority) for this import only, and only if it is
    not on the path already.
    """
    cwd = os.path.abspath(os.getcwd())
    on_path = any(os.path.abspath(p or os.curdir) == cwd for p in sys.path)
    if not on_path:
        sys.path.append(cwd)
    try:
        return importlib.import_module(name)
    finally:
        if not on_path and cwd in sys.path:
            sys.path.remove(cwd)


def _load_model_class(spec: str):
    mod, _, cls = spec.partition(":")
    if not mod or mod.startswith(".") or not cls:
        raise ValueError(f"Expected module:Class (e.g. my_package.my_module:MyModel), got {spec!r}")
    try:
        module = import_model_module(mod)
    except ImportError as e:
        raise ValueError(f"Cannot import module {mod!r} for {spec!r}: {e}. Use module:Class with an "
                         "installed module or one in the working folder.") from e
    try:
        factory = getattr(module, cls)
    except AttributeError as e:
        raise ValueError(f"Module {mod!r} has no class {cls!r}. Use module:Class with a class defined "
                         "or exported by the module.") from e
    return factory()


class StateContext(WorldModelAPI):
    """[EXPERIMENTAL] State-context track (issue #254): hands the true context states to a state-based model.

    Model-based RL dynamics models (PETS and MBPO ensembles, latent models on states) work on states, not images.
    A model for the state track sets ``state_context = True`` and reads ``states`` (K, 11) in ``reset``; frames are
    passed too and may be ignored. Everything after the hand-over is as on the image track: the model only gets
    delta actions and returns poses. ``load_world_model("state:package.module:Class")`` wraps such a model in this
    class, which receives the context states (``privileged``) and adds ``+state_context`` to the model's name, so a
    state-track result is never mistaken for an image-track one. These are not leaderboard tracks.
    """

    privileged = True  # receives the context states: that is what the state track gives every model

    def __init__(self, inner) -> None:
        if not getattr(inner, "state_context", False):
            raise ValueError(f"{getattr(inner, 'name', inner)!r} does not declare state_context = True; the state "
                             "track is for models that read the true context states")
        self.inner = inner
        self.name = f"{inner.name}+state_context"
        self.context = int(inner.context)
        self.predicts_velocity = bool(getattr(inner, "predicts_velocity", False))

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        """Context frames, actions and the true context states (K, 11) -> context poses (K, 6)."""
        if states is None:
            raise ValueError("the state track passes the context states; got none")
        return np.asarray(self.inner.reset(frames, actions, states))

    def step(self, action: np.ndarray) -> np.ndarray:
        """See ``WorldModelAPI.step``."""
        return np.asarray(self.inner.step(action))

    def velocity(self) -> np.ndarray:
        """The wrapped model's velocities, when it predicts them."""
        return np.asarray(self.inner.velocity())


def load_world_model(spec: str, device: str = "cpu", env_id: str = "ModoPushT-v0") -> WorldModelAPI:
    """``oracle`` | ``oracle-true-velocity`` | ``oracle-velocity:{none,pusher,block,both}`` |
    ``oracle-noisy-velocity[:SCALE]`` | ``oracle-readout`` | ``frozen`` | ``path/to/wm.pt`` |
    ``package.module:ClassName`` | ``frames:package.module:ClassName`` (an image-predicting model, read with the
    standard pose reader; Push-T only).

    ``env_id`` only matters for the physics oracle, which simulates that task's scene. ``hf://owner/repo/path/wm.pt``
    (optionally ``@revision``) downloads a checkpoint from the Hugging Face Hub and loads it like a local file.
    ``state:package.module:ClassName`` loads a state-based model for the [EXPERIMENTAL] state-context track
    (``StateContext``). ``plugin:NAME`` (or a bare ``NAME``) loads a model that another installed package registers
    under the ``modo_sim.world_models`` entry point (``modo_sim.plugins``). ``recorded:FOLDER`` replays rollouts
    recorded elsewhere with ``modo_sim.bench.recorded.Recorder``, refusing any that do not match the run.
    """
    if spec.startswith("state:"):
        return StateContext(load_world_model(spec[len("state:"):], device=device, env_id=env_id))
    if spec.startswith("hf://"):
        from modo_sim.bench.hub import download

        return load_world_model(str(download(spec)), device=device, env_id=env_id)
    if spec == "oracle-noisy-velocity" or spec.startswith("oracle-noisy-velocity:"):
        from modo_sim.env import scene_path

        if env_id == "ModoArmPushT-v0":
            raise ValueError("oracle-noisy-velocity supports the planar Push tasks, not ModoArmPushT-v0")
        scale = float(spec.split(":", 1)[1]) if ":" in spec else 1.0
        return NoisyVelocityOracle(scene_path(env_id), scale=scale)
    if spec.startswith("oracle-velocity:"):
        from modo_sim.env import scene_path

        if env_id == "ModoArmPushT-v0":
            raise ValueError("oracle-velocity supports the planar Push tasks, not ModoArmPushT-v0")
        return PartVelocityOracle(scene_path(env_id), part=spec.split(":", 1)[1])
    if spec in ("oracle", "oracle-true-velocity"):
        import gymnasium as gym

        from modo_sim.env import scene_path

        try:
            gym.spec(env_id)
        except gym.error.Error as e:
            raise ValueError(f"Unknown task {env_id!r}; use ModoPushT-v0, ModoPushL-v0 or ModoPushTPosts-v0.") from e
        if env_id == "ModoArmPushT-v0":  # the arm's scene moves the tool through inverse kinematics
            return ArmPhysicsOracle(true_velocity=spec == "oracle-true-velocity")
        return PhysicsOracle(scene_path(env_id), true_velocity=spec == "oracle-true-velocity")
    if spec == "oracle-readout" or spec.startswith("frames:"):
        if env_id != "ModoPushT-v0":
            raise ValueError("the standard pose reader knows the Push-T scene only")
        if spec == "oracle-readout":
            return ReadoutOracle()
        return FrameModel(_load_model_class(spec[len("frames:"):]))
    if spec == "frozen":
        return FrozenWorld()
    if spec.startswith("recorded:"):  # rollouts recorded elsewhere, checked by hash (#435)
        from modo_sim.bench.recorded import RecordedWorldModel

        return RecordedWorldModel(spec[len("recorded:"):], env_id=env_id)
    from modo_sim.plugins import make_world_model, resolve_world_model

    path = Path(spec)
    exists = path.exists()
    plugin = None if exists else resolve_world_model(spec)   # entry points of other packages (#481)
    if plugin is not None or (":" in spec and not exists and not path.is_absolute()):
        if plugin is not None:
            model = make_world_model(plugin)
        else:
            model = _load_model_class(spec)
        # Duck-typed, so models need not subclass WorldModelAPI.
        missing = [attr for attr in ("reset", "step", "context", "name") if not hasattr(model, attr)]
        if missing:
            raise ValueError(f"World model {spec!r} is missing {', '.join(missing)}. Implement reset() and "
                             "step() and set context and name (see WorldModelAPI).")
        if getattr(model, "privileged", False) and os.environ.get("MODO_ALLOW_PRIVILEGED") != "1":
            # Only the built-in references may read true simulator states. A submitted model that asks for them
            # would be scored on information the benchmark withholds, so refuse unless explicitly allowed for research.
            raise PermissionError(f"{spec} declares privileged=True; external world models never receive true states. "
                                  "Set MODO_ALLOW_PRIVILEGED=1 only for your own experiments; such results cannot be "
                                  "submitted to the leaderboard.")
        model.privileged = bool(getattr(model, "privileged", False))
        return model
    if not exists:
        raise FileNotFoundError(f"World model {spec!r} not found. Use a checkpoint file (e.g. path/to/wm.pt) "
                                "or module:Class.")
    if path.is_dir():
        raise ValueError(f"World model {spec!r} is a directory. Use a checkpoint file (e.g. path/to/wm.pt).")
    return ModoWorldModelV0(spec, device)
