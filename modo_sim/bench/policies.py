# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Benchmark policies: the wrappers ``make_policy`` builds, and per-start-state copies (``clone_policy``).

Moved out of ``modo_sim/bench/fidelity.py`` without changes; every name is still importable from there.
"""

from __future__ import annotations

import functools
from pathlib import Path

import mujoco
import numpy as np
import torch

from modo_sim.physics.mujoco_backend import WORKSPACE_LIMIT, MujocoBackend

class Policy:
    """Position-action policy acting on a history of 11-D states."""

    name = "policy"

    @property
    def fingerprint(self) -> str:
        """What makes this policy's actions unique; part of the ground-truth cache key.

        Checkpoint policies use the file hash. Scripted policies (planners, chase rule) also carry a hash of the
        source code that decides their actions, so editing a planner does not reuse stale cached rollouts.
        """
        fp = getattr(self, "_fingerprint", self.name)
        src = scripted_source_hash(self)
        return fp if src is None else f"{fp}|src:{src}"

    def reset(self, seed: int) -> None:
        """Start a new episode; ``seed`` fixes any randomness the policy draws during it."""
        self.queue: list[np.ndarray] = []

    def __call__(self, history: list[np.ndarray]) -> np.ndarray:  # returns position action
        raise NotImplementedError


class DiffusionPolicyWrapper(Policy):
    def __init__(self, path: Path) -> None:
        from modo_sim.policies.diffusion import DDPM, load_policy

        self.name = path.stem
        self._fingerprint = _file_sha256(path)
        self.pol = load_policy(path)
        self.ddpm = DDPM(100)
        self.default_execute, self.max_execute = int(self.pol.Ta), int(self.pol.Tp)

    def set_execute(self, n: int) -> None:
        """Execute the first ``n`` of the ``Tp`` predicted actions before re-planning (issue #492)."""
        self.pol.Ta = int(n)

    def reset(self, seed: int) -> None:
        """Clear the action chunk and seed the diffusion sampler for this episode."""
        self.queue = []
        self.gen = torch.Generator().manual_seed(seed)

    def __call__(self, history):
        if not self.queue:
            h = [history[0]] * max(0, self.pol.To - len(history)) + list(history[-self.pol.To:])
            # a pose-only policy (trained with --pose-only) gets the poses alone: velocities are dropped here
            o = torch.from_numpy(np.stack([self.pol.observe(x) for x in h]).astype(np.float32))[None]
            self.queue = list(self.pol.act(o, self.ddpm, 16, self.gen)[0].numpy())
        return np.clip(self.queue.pop(0), -1, 1).astype(np.float32)


class BCPolicyWrapper(Policy):
    """A behaviour-cloning MLP from ``training/train_bc.py`` (state -> delta action) as a policy family.

    It predicts delta actions; they are turned into the position target they command, like the
    scripted expert, so physics and the world model execute the same move.
    """

    def __init__(self, path: Path) -> None:
        from modo_sim.policies.bc import MLPPolicy

        from modo_sim.checkpoints import safe_load

        ck = safe_load(path, map_location="cpu")
        sd = ck["state_dict"]
        self.chunk, self.execute = int(ck.get("chunk", 1)), int(ck.get("execute", 1))
        self.default_execute, self.max_execute = self.execute, self.chunk
        self.model = MLPPolicy(sd["obs_mean"].shape[0], 2 * self.chunk)
        self.model.load_state_dict(sd)
        self.model.eval()
        self.name = path.stem
        self._fingerprint = _file_sha256(path)
        self.b = MujocoBackend()

    def set_execute(self, n: int) -> None:
        """Execute the first ``n`` of the ``chunk`` predicted actions before re-planning (issue #492)."""
        self.execute = int(n)

    def reset(self, seed: int) -> None:
        """Clear the action chunk; the network is deterministic, so ``seed`` is unused."""
        self.queue = []

    def __call__(self, history):
        s = np.asarray(history[-1], np.float32)
        if not self.queue:
            with torch.no_grad():
                out = self.model(torch.from_numpy(s)[None])[0].numpy()
            self.queue = list(out.reshape(self.chunk, 2)[: self.execute])
        delta = np.clip(self.queue.pop(0), -1, 1).astype(np.float64)
        target = s[:2].astype(np.float64) + delta * self.b.action_scale
        return np.clip(target / self.b.workspace_limit, -1, 1).astype(np.float32)


class RandomPolicy(Policy):
    name = "random"

    def reset(self, seed: int) -> None:
        """Seed the random moves of this episode."""
        self.rng = np.random.default_rng(seed)

    def __call__(self, history):
        cur = history[-1][:2] / WORKSPACE_LIMIT
        return np.clip(cur + self.rng.uniform(-0.06, 0.06, 2), -1, 1).astype(np.float32)


class HoldPolicy(Policy):
    name = "hold"

    def reset(self, seed: int) -> None:
        """Nothing to reset: the policy always commands the pusher's current position."""

    def __call__(self, history):
        return np.clip(history[-1][:2] / 0.315, -1, 1).astype(np.float32)


class SampleHoldPolicy(Policy):
    """Another policy run at a lower rate (issue #491): asked every ``every`` control steps, its position target held
    in between, as a robot whose policy runs slower than its 50 Hz controller would do. ``every=1`` is the policy
    itself."""

    def __init__(self, inner: Policy, every: int) -> None:
        if int(every) < 1:
            raise ValueError(f"every must be >= 1, got {every}")
        self.inner, self.every = inner, int(every)
        self.name = inner.name if self.every == 1 else f"{inner.name}@{50 / self.every:g}Hz"
        self._fingerprint = inner.fingerprint if self.every == 1 else f"hold{self.every}:{inner.fingerprint}"

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def __getattr__(self, name: str):
        # anything else (a planner's backend, set_target) is the inner policy's
        if name in ("inner", "every", "_fingerprint", "__setstate__", "__getstate__"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)
        self._t, self._held = 0, None

    def __call__(self, history):
        if self._held is None or self._t % self.every == 0:
            self._held = np.asarray(self.inner(history), np.float32)
        self._t += 1
        return self._held.copy()


class ExecutionHorizonPolicy(Policy):
    """A chunking policy run with another execution horizon (issue #492): it re-plans after executing ``execute`` of
    its predicted actions open-loop instead of its own default. Works for policies that predict action chunks and
    say how many they may execute (``default_execute``, ``max_execute``, ``set_execute``): Diffusion Policy and
    chunked behaviour cloning. At the policy's default horizon it is the policy itself, name and cache key
    included."""

    def __init__(self, inner: Policy, execute: int) -> None:
        if not hasattr(inner, "set_execute"):
            raise ValueError(f"{inner.name} does not predict action chunks: no execution horizon to change")
        lo, hi = 1, int(getattr(inner, "max_execute"))
        if not lo <= int(execute) <= hi:
            raise ValueError(f"{inner.name}: execution horizon must be between {lo} and its predicted chunk "
                             f"length {hi}, got {execute}")
        self.inner, self.execute = inner, int(execute)
        default = int(getattr(inner, "default_execute"))
        inner.set_execute(self.execute)  # type: ignore[attr-defined]
        same = self.execute == default
        self.name = inner.name if same else f"{inner.name}@exec{self.execute}"
        self._fingerprint = inner.fingerprint if same else f"exec{self.execute}:{inner.fingerprint}"

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def __getattr__(self, name: str):
        if name in ("inner", "execute", "_fingerprint", "__setstate__", "__getstate__"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)

    def __call__(self, history):
        return self.inner(history)


class DelayedPolicy(Policy):
    """Another policy whose commands reach the robot ``delay`` control steps late (issue #463), and are lost with
    probability ``drop``; until a command arrives, and when one is lost, the robot keeps its current command
    (at the start: holding the pusher where it is). ``delay=0, drop=0`` is the policy itself."""

    def __init__(self, inner: Policy, delay: int, drop: float = 0.0) -> None:
        if int(delay) < 0 or not 0.0 <= float(drop) < 1.0:
            raise ValueError(f"need delay >= 0 and 0 <= drop < 1, got {delay}, {drop}")
        self.inner, self.delay, self.drop = inner, int(delay), float(drop)
        tag = "" if not (self.delay or self.drop) else f"+delay{self.delay}" + (f"-drop{self.drop:g}" if self.drop else "")
        self.name = inner.name + tag
        self._fingerprint = inner.fingerprint if not tag else f"{tag[1:]}:{inner.fingerprint}"

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def __getattr__(self, name: str):
        if name in ("inner", "delay", "drop", "_fingerprint", "__setstate__", "__getstate__"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)
        self._pending: list[np.ndarray | None] = []
        self._current: np.ndarray | None = None
        self._rng = np.random.default_rng([int(seed), 463])

    def __call__(self, history):
        cmd = np.asarray(self.inner(history), np.float32)
        lost = bool(self.drop) and self._rng.random() < self.drop
        self._pending.append(None if lost else cmd)
        arrived = self._pending.pop(0) if len(self._pending) > self.delay else None
        if arrived is None:
            arrived = self._current if self._current is not None else \
                np.clip(history[-1][:2] / 0.315, -1, 1).astype(np.float32)
        self._current = arrived
        return arrived.copy()


class ExpertPolicy(Policy):
    """The scripted ModoPushT expert as a second policy family, made worse by epsilon noise.

    It observes only the state history it is given (inside a world model: the probed
    state) and plans on its own MuJoCo copy synced to that state. With probability
    ``eps`` each step's action is replaced by a uniform random delta action, which gives
    a family of policies of graded quality that does not come from imitation learning.
    """

    def __init__(self, eps: float, xml_path: str | Path | None = None) -> None:
        from modo_sim.experts import PushTExpert

        self.eps = float(eps)
        self.name = f"expert_eps{self.eps:g}"
        self.b = MujocoBackend(xml_path=xml_path)
        self.expert = PushTExpert(self.b)

    def reset(self, seed: int) -> None:
        """Reset the planner's MuJoCo copy to the episode's target and seed the noise."""
        self.b.reset(seed=seed)  # same target pose as the episode; the state is synced below
        self.expert.reset()
        self.rng = np.random.default_rng(10_000 + seed)

    def _sync(self, s: np.ndarray) -> None:
        b, d, q, v = self.b, self.b.data, self.b._qpos_idx, self.b._dof_idx
        d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = s[0], s[1]
        d.qvel[v["pusher_x"]], d.qvel[v["pusher_y"]] = s[2], s[3]
        d.qpos[q["t_x"]], d.qpos[q["t_y"]], d.qpos[q["t_yaw"]] = s[4], s[5], np.arctan2(s[7], s[6])
        d.qvel[v["t_x"]], d.qvel[v["t_y"]], d.qvel[v["t_yaw"]] = s[8], s[9], s[10]
        d.ctrl[0], d.ctrl[1] = s[0], s[1]
        mujoco.mj_forward(b.model, d)

    def __call__(self, history):
        s = np.asarray(history[-1], np.float64)
        self._sync(s)
        delta = self.expert()
        if self.rng.random() < self.eps:
            delta = self.rng.uniform(-1, 1, 2)
            self.expert.reset()  # the plan no longer matches the state: replan next step
        target = s[:2] + np.asarray(delta, np.float64) * self.b.action_scale
        return np.clip(target / self.b.workspace_limit, -1, 1).astype(np.float32)




class InsertControllerPolicy(Policy):
    """The insertion task's feedback controller (``ModoInsert-v0``) as a policy family, made worse by noise.

    Unlike the planner it plans nothing: each step it computes the push from the current block and pusher pose
    (``modo_sim.env.insert.insert_delta``), so inside a world model it reacts to the imagined pose directly. With
    probability ``eps`` a step's action is replaced by a uniform random delta, as for ``ExpertPolicy``.
    """

    def __init__(self, eps: float, xml_path: str | Path | None = None) -> None:
        from modo_sim.physics.mujoco_backend import INSERT_SCENE_PATH

        self.eps = float(eps)
        self.name = f"insertctl_eps{self.eps:g}"
        b = MujocoBackend(xml_path=xml_path or INSERT_SCENE_PATH)
        self.action_scale, self.workspace_limit = float(b.action_scale), float(b.workspace_limit)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(20_000 + seed)

    def __call__(self, history):
        from modo_sim.env.insert import insert_delta

        s = np.asarray(history[-1], np.float64)
        delta = insert_delta(s[4:6], float(np.arctan2(s[7], s[6])), s[0:2], self.action_scale)
        if self.rng.random() < self.eps:
            delta = self.rng.uniform(-1, 1, 2)
        target = s[:2] + np.asarray(delta, np.float64) * self.action_scale
        return np.clip(target / self.workspace_limit, -1, 1).astype(np.float32)


class SpiralSearchPolicy(Policy):
    """A second scripted family for ``ModoInsert-v0``: press the T towards the slot while a spiral search sweeps the
    pressing point from side to side around the yaw-aligned point (``modo_sim.env.insert.spiral_offset``), where
    ``insertctl`` presses at the aligned point alone. It uses the same approach around the block (``insert_delta``). With probability ``eps`` a
    step's action is replaced by a uniform random delta, as for the other scripted families.
    """

    def __init__(self, eps: float, xml_path: str | Path | None = None) -> None:
        from modo_sim.physics.mujoco_backend import INSERT_SCENE_PATH

        self.eps = float(eps)
        self.name = f"spiral_eps{self.eps:g}"
        b = MujocoBackend(xml_path=xml_path or INSERT_SCENE_PATH)
        self.action_scale, self.workspace_limit = float(b.action_scale), float(b.workspace_limit)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(30_000 + seed)
        self.step = 0

    def __call__(self, history):
        from modo_sim.env.insert import insert_delta, spiral_offset

        s = np.asarray(history[-1], np.float64)
        yaw = float(np.arctan2(s[7], s[6]))
        delta = insert_delta(s[4:6], yaw, s[0:2], self.action_scale, offset=spiral_offset(self.step, yaw))
        self.step += 1
        if self.rng.random() < self.eps:
            delta = self.rng.uniform(-1, 1, 2)
        target = s[:2] + np.asarray(delta, np.float64) * self.action_scale
        return np.clip(target / self.workspace_limit, -1, 1).astype(np.float32)


def to_delta(pos_action: np.ndarray, pusher_xy: np.ndarray, backend: MujocoBackend) -> np.ndarray:
    """Position action -> the delta action that commands the same target (as far as it can)."""
    target = pos_action * backend.workspace_limit
    return np.clip((target - pusher_xy) / backend.action_scale, -1, 1).astype(np.float32)


def _file_sha256(path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HeldOutPolicy(Policy):
    """A policy of the held-out family (modo_sim.policies.heldout): never in any world model's training data."""

    def __init__(self, kind: str, eps: float, xml_path: str | Path | None = None) -> None:
        from modo_sim.policies.heldout import ChasePolicy, PlannerPolicy

        self.inner = PlannerPolicy(eps, xml_path) if kind == "cem" else ChasePolicy(eps)
        self.name = self.inner.name

    def reset(self, seed: int) -> None:
        """Reset the wrapped planner or chase rule for a new episode."""
        self.queue = []
        self.inner.reset(seed)

    def __call__(self, history):
        return self.inner(history)


# Every policy kind make_policy builds. Kinds that own a simulator (a planner's MuJoCo copy, or the backend the BC
# wrapper converts actions with) are rebuilt for each start state by clone_policy; the others create their
# per-episode state (queue, random generator) in reset() and share only read-only network weights.
POLICY_KINDS = ("dp", "bc", "expert", "insertctl", "spiral", "cem", "chase", "sched", "mpc", "random", "hold", "lerobot", "gbc",
                "ppo", "rate", "delay")
STATEFUL_KINDS = ("bc", "expert", "insertctl", "spiral", "cem", "chase", "sched", "mpc", "lerobot", "gbc", "ppo", "rate",
                  "delay")


def _scripted_sources(policy) -> list | None:
    """The classes and modules whose code decides a scripted policy's actions (None for other policies)."""
    import modo_sim.experts as experts

    if isinstance(policy, HeldOutPolicy):
        import modo_sim.policies.heldout as heldout

        return [HeldOutPolicy, heldout]
    if isinstance(policy, ExpertPolicy):
        own = [type(policy)] if type(policy) is not ExpertPolicy else []
        return [ExpertPolicy, *own, experts]
    if isinstance(policy, InsertControllerPolicy):
        from modo_sim.env import insert

        return [InsertControllerPolicy, insert.insert_delta]
    if isinstance(policy, SpiralSearchPolicy):
        from modo_sim.env import insert

        return [SpiralSearchPolicy, insert.insert_delta, insert.spiral_offset]
    return None


@functools.lru_cache(maxsize=None)
def _source_digest(objs: tuple) -> str:
    import hashlib
    import inspect

    return hashlib.sha256("\n".join(inspect.getsource(o) for o in objs).encode()).hexdigest()[:12]


def scripted_source_hash(policy) -> str | None:
    """Short hash of the source of a scripted policy's behaviour, or None for checkpoint and simple policies."""
    objs = _scripted_sources(policy)
    return None if objs is None else _source_digest(tuple(objs))


def make_policy(spec: tuple, xml_path: str | Path | None = None) -> Policy:
    """Build a policy from a spec tuple: ``("dp", path)``, ``("bc", path)``, ``("expert", eps)``,
    ``("insertctl", eps)``, ``("cem", eps)``, ``("chase", eps)``, ``("sched", kind, eps)``, ``("mpc", samples, horizon)``, ``("random",)``,
    ``("hold",)``, ``("lerobot", repo_id_or_folder[, convention])``, ``("gbc", checkpoint)``, ``("ppo", snapshot.zip)`` or
    ``("rate", every, *inner_spec)`` (the inner policy asked every ``every`` steps, its action held in between) or
    ``("delay", steps, drop, *inner_spec)`` (its commands arriving ``steps`` late, each lost with probability ``drop``) or
    ``("chunk", n, *inner_spec)`` (a chunking policy re-planning after ``n`` executed actions). ``sched`` and ``mpc`` are in :mod:`modo_sim.bench.extra_policies`.

    ``xml_path`` is the scene the scripted planners plan on (default: the task's own scene).
    """
    kind = spec[0]
    if kind == "delay":  # ("delay", steps, drop, *inner_spec): commands arrive `steps` late (issue #463)
        return DelayedPolicy(make_policy(tuple(spec[3:]), xml_path), int(spec[1]), float(spec[2]))
    if kind == "chunk":  # ("chunk", n, *inner_spec): re-plan after n executed actions (issue #492)
        return ExecutionHorizonPolicy(make_policy(tuple(spec[2:]), xml_path), int(spec[1]))
    if kind == "rate":  # ("rate", every, *inner_spec): the inner policy asked every `every` steps (issue #491)
        return SampleHoldPolicy(make_policy(tuple(spec[2:]), xml_path), int(spec[1]))
    if kind == "ppo":   # ("ppo", snapshot.zip): Stable-Baselines3 PPO, see modo_sim.bench.ppo_policy
        from modo_sim.bench.ppo_policy import PPOPolicy

        return PPOPolicy(spec[1])
    if kind == "gbc":   # ("gbc", checkpoint): goal-conditioned BC, see modo_sim.bench.goal_pool
        from modo_sim.bench.goal_pool import GoalBCPolicy

        return GoalBCPolicy(spec[1])
    if kind in ("sched", "mpc"):
        from modo_sim.bench.extra_policies import make_extra_policy

        return make_extra_policy(spec, xml_path)
    if kind in ("cem", "chase"):
        return HeldOutPolicy(kind, spec[1], xml_path)
    if kind == "lerobot":   # ("lerobot", repo_id or folder[, convention]); see modo_sim.bench.lerobot_policy
        from modo_sim.bench.lerobot_policy import LeRobotPolicy

        return LeRobotPolicy(spec[1], *spec[2:3], xml_path=xml_path)  # type: ignore[misc]  # spec[2:3] holds at most the convention
    if kind == "dp":
        return DiffusionPolicyWrapper(Path(spec[1]))
    if kind == "bc":
        return BCPolicyWrapper(Path(spec[1]))
    if kind == "expert":
        return ExpertPolicy(spec[1], xml_path)
    if kind == "insertctl":
        return InsertControllerPolicy(spec[1], xml_path)
    if kind == "spiral":
        return SpiralSearchPolicy(spec[1], xml_path)
    if kind == "random":
        return RandomPolicy()
    if kind == "hold":
        return HoldPolicy()
    raise ValueError(f"unknown policy kind {kind!r}; known kinds: {', '.join(POLICY_KINDS)}")


def clone_policy(spec: tuple, pol: Policy, xml_path: str | Path | None = None) -> Policy:
    """An independent policy object for another seed (the scripted expert owns a simulator)."""
    import copy

    return make_policy(spec, xml_path) if spec[0] in STATEFUL_KINDS else copy.copy(pol)

