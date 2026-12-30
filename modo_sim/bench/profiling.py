# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Where a benchmark run spends its time (``fidelity.py --profile``, issue #380).

``Profile`` keeps exclusive wall time per component: time spent in a component that calls another measured
component is counted once, in the inner one. Two components absorb what they call: a policy's own planning (the
scripted expert simulates its plans in MuJoCo) stays ``policy``, and a world model's simulation (the physics
oracle steps MuJoCo) stays ``world_model``. Pose reading from frames is always counted on its own, also inside a
world model.

Components:

* ``physics_step``: ``MujocoBackend.step`` in the ground-truth rollouts (MuJoCo stepping).
* ``rendering``: ``MujocoBackend.render_rgb`` (the frames a world model is handed).
* ``observation``: the state and pose readouts of the backend (``get_proprio_state``, ``get_t_block_state``,
  ``get_object_poses``, ``coverage_metrics``).
* ``policy``: every policy call, in physics and inside the world model.
* ``world_model``: ``reset``, ``step``, the velocity and full-state calls and their batch forms.
* ``pose_reading``: ``modo_sim.bench.pose_reader.read_pose`` and ``ModoWorldModel.read_pose``.
* ``ground_truth_cache``: reading and writing ``--gt-cache`` entries (``cached_ground_truth`` itself).
* ``ground_truth_loop`` and ``imagined_loop``: the rest of the two rollout loops (Gymnasium, action conversion,
  scoring, velocity estimates).
* ``other``: everything else in ``evaluate_policy`` (loading the model and policy, the replay metrics).

Times are seconds of wall clock on the machine that ran it; with ``--workers`` they are summed over the worker
processes. They describe that machine, not the benchmark.
"""

from __future__ import annotations

import contextlib
import functools
import time
from typing import Any, Callable, Iterator

ABSORBING = frozenset({"policy", "world_model"})
ALWAYS = frozenset({"pose_reading"})
COMPONENTS = ("physics_step", "rendering", "observation", "policy", "world_model", "pose_reading",
              "ground_truth_cache", "ground_truth_loop", "imagined_loop", "other")


class Profile:
    """Exclusive wall time and call counts per component."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.counts: dict[str, int] = {}
        self.total = 0.0                     # seconds in evaluate_policy, the sum of all components
        self.batch_sizes: set[int] = set()   # start states run together through the world model's batch path
        self._stack: list[list[Any]] = []   # [name, start, child seconds]

    def _recording(self, name: str) -> bool:
        return name in ALWAYS or not any(frame[0] in ABSORBING for frame in self._stack)

    @contextlib.contextmanager
    def section(self, name: str) -> Iterator[None]:
        if not self._recording(name):
            yield
            return
        frame: list[Any] = [name, time.perf_counter(), 0.0]
        self._stack.append(frame)
        try:
            yield
        finally:
            self._stack.pop()
            elapsed = time.perf_counter() - frame[1]
            self.seconds[name] = self.seconds.get(name, 0.0) + elapsed - frame[2]
            self.calls[name] = self.calls.get(name, 0) + 1
            if self._stack:
                self._stack[-1][2] += elapsed

    def count(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + n

    def merge(self, other: dict) -> None:
        """Add a ``to_dict()`` from another process."""
        for name, entry in other.get("components", {}).items():
            self.seconds[name] = self.seconds.get(name, 0.0) + entry["seconds"]
            self.calls[name] = self.calls.get(name, 0) + entry["calls"]
        for name, n in other.get("counts", {}).items():
            self.count(name, n)
        self.total += other.get("seconds", 0.0)
        self.batch_sizes.update(other.get("batch_sizes", []))

    def to_dict(self) -> dict:
        return {"components": {n: {"seconds": round(self.seconds[n], 6), "calls": self.calls[n]}
                               for n in COMPONENTS if n in self.seconds},
                "counts": dict(sorted(self.counts.items())),
                "seconds": round(self.total, 6), "batch_sizes": sorted(self.batch_sizes)}


def _wrap(prof: Profile, name: str, fn: Callable) -> Callable:
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        with prof.section(name):
            return fn(*args, **kwargs)
    inner.__wrapped_by_profile__ = True  # type: ignore[attr-defined]
    return inner


@contextlib.contextmanager
def patched(targets: list[tuple[Any, str, str]], prof: Profile) -> Iterator[None]:
    """Wrap ``getattr(owner, attr)`` in ``prof.section(name)`` for each ``(owner, attr, name)``; restore after.

    An owner may be a class or a module; a missing attribute is skipped, and each (owner, attr) is wrapped once.
    """
    saved: list[tuple[Any, str, Any, bool]] = []
    seen: set[tuple[int, str]] = set()
    try:
        for owner, attr, name in targets:
            if (id(owner), attr) in seen:
                continue
            seen.add((id(owner), attr))
            had = attr in vars(owner)
            original = vars(owner)[attr] if had else getattr(owner, attr, None)
            if original is None or getattr(original, "__wrapped_by_profile__", False):
                continue
            saved.append((owner, attr, original, had))
            setattr(owner, attr, _wrap(prof, name, original))
        yield
    finally:
        for owner, attr, original, had in reversed(saved):
            if had:
                setattr(owner, attr, original)
            else:
                delattr(owner, attr)


WORLD_MODEL_METHODS = ("reset", "step", "velocity", "full_state", "reset_batch", "step_batch", "velocity_batch",
                       "full_state_batch")
OBSERVATION_METHODS = ("get_proprio_state", "get_t_block_state", "get_object_poses", "coverage_metrics")


def targets_for(policy_classes: list[type], world_model_class: type) -> list[tuple[Any, str, str]]:
    """What ``evaluate_policy`` wraps for one policy and one world model."""
    from modo_sim.bench import fidelity, pose_reader, protocol
    from modo_sim.neural.world_model import ModoWorldModel
    from modo_sim.physics.mujoco_backend import MujocoBackend

    t: list[tuple[Any, str, str]] = [(MujocoBackend, "step", "physics_step"),
                                     (MujocoBackend, "render_rgb", "rendering")]
    t += [(MujocoBackend, m, "observation") for m in OBSERVATION_METHODS]
    t += [(c, "__call__", "policy") for c in policy_classes]
    t += [(world_model_class, m, "world_model") for m in WORLD_MODEL_METHODS if hasattr(world_model_class, m)]
    t += [(pose_reader, "read_pose", "pose_reading"), (ModoWorldModel, "read_pose", "pose_reading")]
    for mod in (protocol, fidelity):
        t += [(mod, "cached_ground_truth", "ground_truth_cache"), (mod, "run_ground_truth", "ground_truth_loop"),
              (mod, "run_imagined", "imagined_loop"), (mod, "run_imagined_batch", "imagined_loop")]
    return t
