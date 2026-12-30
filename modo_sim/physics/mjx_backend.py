# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""[EXPERIMENTAL] MJX (MuJoCo in JAX) stepping of the Push-T scene for batched ground truth (issue #265).

A prototype: it steps many Push-T start states at once with ``mujoco.mjx`` (``jax.vmap`` over episodes,
``jax.jit`` per control step), with the same action rule as ``MujocoBackend.step`` (a delta action moves the
pusher's position target by ``action * 0.02`` m, clipped to the workspace, then 10 physics steps of 2 ms). The
benchmark does not use it; nothing changes without the ``mjx`` extra (``pip install modo-sim[mjx]``).

One change to the scene is needed: MJX has no cylinder-box collision, so the pusher's colliding cylinder (radius
22 mm, half-height 22 mm) is replaced by a sphere with the same radius and centre when the model is built
(``mjx_spec``). It is as wide as the cylinder at the block's mid-height, where the two touch, and rests on the same
point of the table. The comparison below is on that sphere scene, CPU MuJoCo against MJX;
``cylinder_vs_sphere`` measures what the swap itself changes on CPU.

Measured locally (``python -m modo_sim.physics.mjx_backend --compare``, float64, seeds 0 to 2, 100 control steps,
largest absolute difference over all steps):

* ``hold`` and ``random`` policies (no block contact in these episodes): MJX equals CPU MuJoCo exactly;
* ``chase`` (steer at the block, the golden-physics controller): pusher 2.1 mm, block 7.4 mm, yaw 0.051 rad.
  MJX solves contacts with its own implementation, so contact-rich rollouts drift apart over time.

Run ``python -m modo_sim.physics.mjx_backend --speed --batch 1024`` on a GPU for the timing (Kaggle T4 for #265).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

JOINTS = ("pusher_x", "pusher_y", "t_x", "t_y", "t_yaw")
N_SUBSTEPS = 10
ACTION_SCALE = 0.02
WORKSPACE_LIMIT = 0.3


def _require():
    try:
        import jax
        from mujoco import mjx
    except ImportError as e:  # pragma: no cover - depends on the extra
        raise ImportError("the MJX backend needs the mjx extra: pip install 'modo-sim[mjx]'") from e
    return jax, mjx


def mjx_spec(xml_path: str | Path | None = None):
    """The scene as an ``MjSpec`` with every cylinder turned into a capsule of the same size (see the docstring)."""
    import mujoco

    from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

    spec = mujoco.MjSpec.from_file(str(xml_path or DEFAULT_SCENE_PATH))
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER and (g.contype or g.conaffinity):
            # Same radius and centre: the same width at the block's mid-height (the pusher's centre is level with
            # the block's) and the same lowest point on the table. A capsule would not do: its half-length
            # excludes the end caps, so it would reach below the table.
            g.type = mujoco.mjtGeom.mjGEOM_SPHERE
            g.size = [g.size[0], 0.0, 0.0]
    return spec


def mjx_model(xml_path: str | Path | None = None):
    """``(mj_model, mjx_model)`` for the sphere scene."""
    _, mjx = _require()
    m = mjx_spec(xml_path).compile()
    return m, mjx.put_model(m)


def _qpos_index(m) -> list[int]:
    import mujoco

    return [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in JOINTS]


class MjxPushT:
    """Batched Push-T physics in MJX: ``reset`` from CPU states, ``step(actions)``, ``poses()``."""

    def __init__(self, xml_path: str | Path | None = None) -> None:
        jax, mjx = _require()
        import jax.numpy as jnp

        self.m, self.mx = mjx_model(xml_path)
        self.qi = _qpos_index(self.m)
        px, py = self.qi[0], self.qi[1]
        mx = self.mx

        def control_step(d, a):
            target = jnp.clip(jnp.stack([d.qpos[px], d.qpos[py]]) + a * ACTION_SCALE, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
            d = d.replace(ctrl=target.astype(d.ctrl.dtype))
            for _ in range(N_SUBSTEPS):   # unrolled: lax.scan rejects the int64 contact fields under x64
                d = mjx.step(mx, d)
            return d

        self._step = jax.jit(jax.vmap(control_step))
        self._jnp = jnp
        self.data: Any = None   # an mjx.Data batch after reset()

    def reset(self, states: list) -> None:
        """Start one episode per state in ``states``: anything with ``qpos``, ``qvel`` and ``ctrl`` (a CPU
        ``MjData``, from this model or the original cylinder scene, which has the same joints and actuators)."""
        import jax
        import mujoco

        _, mjx = _require()
        ds = []
        for s in states:
            d = mujoco.MjData(self.m)
            d.qpos[:], d.qvel[:], d.ctrl[:] = s.qpos, s.qvel, s.ctrl
            mujoco.mj_forward(self.m, d)
            ds.append(mjx.put_data(self.m, d))
        self.data = jax.tree_util.tree_map(lambda *x: self._jnp.stack(x), *ds)

    def step(self, actions: np.ndarray) -> None:
        """One control step (20 ms) for every episode; ``actions`` (B, 2) delta actions in [-1, 1]."""
        a = self._jnp.asarray(np.clip(np.asarray(actions, np.float64), -1, 1), dtype=self.data.qpos.dtype)
        self.data = self._step(self.data, a)

    def poses(self) -> np.ndarray:
        """(B, 5): pusher x, y, block x, y, yaw."""
        return np.asarray(self.data.qpos)[:, self.qi]


def _cpu_states(seeds, xml_path=None) -> list:
    """Start states drawn by ``MujocoBackend.reset(seed)``, as ``MjData`` of the sphere scene."""
    import mujoco

    from modo_sim.physics.mujoco_backend import MujocoBackend

    b = MujocoBackend(xml_path=xml_path)
    cap = mjx_spec(xml_path).compile()
    out = []
    for s in seeds:
        b.reset(seed=int(s))
        d = mujoco.MjData(cap)
        d.qpos[:], d.qvel[:], d.ctrl[:] = b.data.qpos, b.data.qvel, b.data.ctrl
        mujoco.mj_forward(cap, d)
        out.append(d)
    return out


def _action(policy: str, pose: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if policy == "hold":
        return np.zeros(2)
    a = rng.uniform(-1, 1, 2)
    if policy == "chase":   # as scripts/make_golden.py: steer at the block, plus noise
        a = np.clip((pose[2:4] - pose[0:2]) / 0.02, -1, 1) * 0.8 + 0.4 * a
    return np.clip(a, -1, 1)


def compare(policy: str = "hold", seeds=(0, 1, 2), steps: int = 100, xml_path=None) -> dict:
    """Largest |CPU MuJoCo - MJX| per pose component over ``steps`` control steps, same sphere scene and actions.

    Actions are chosen from the CPU rollout's poses and applied to both, so the two see the same action sequence.
    """
    import mujoco

    sim = MjxPushT(xml_path)
    cpu = _cpu_states(seeds, xml_path)
    m = mjx_spec(xml_path).compile()   # same sphere scene as sim.m, its own copy for the CPU side
    sim.reset(cpu)
    rngs = [np.random.default_rng(int(s)) for s in seeds]
    worst = np.zeros(5)
    for _ in range(steps):
        poses = np.stack([d.qpos[sim.qi] for d in cpu])
        acts = np.stack([_action(policy, p, r) for p, r in zip(poses, rngs)])
        for d, a in zip(cpu, acts):
            px, py = d.qpos[sim.qi[0]], d.qpos[sim.qi[1]]
            d.ctrl[:] = np.clip(np.array([px, py]) + a * ACTION_SCALE, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
            mujoco.mj_step(m, d, nstep=N_SUBSTEPS)
        sim.step(acts)
        worst = np.maximum(worst, np.abs(np.stack([d.qpos[sim.qi] for d in cpu]) - sim.poses()).max(0))
    return {"policy": policy, "seeds": list(map(int, seeds)), "steps": steps,
            "max_abs_diff": dict(zip(JOINTS, map(float, worst)))}


def cylinder_vs_sphere(policy: str = "chase", seeds=(0, 1, 2), steps: int = 100) -> dict:
    """What the cylinder-to-sphere swap changes on CPU MuJoCo (largest |difference| per pose component)."""
    import mujoco

    from modo_sim.physics.mujoco_backend import MujocoBackend

    cap = mjx_spec().compile()   # sphere scene
    qi = _qpos_index(cap)
    b = MujocoBackend()
    worst = np.zeros(5)
    for s in seeds:
        b.reset(seed=int(s))
        d = mujoco.MjData(cap)
        d.qpos[:], d.qvel[:], d.ctrl[:] = b.data.qpos, b.data.qvel, b.data.ctrl
        rng = np.random.default_rng(int(s))
        for _ in range(steps):
            pose = np.array([b.data.qpos[b._qpos_idx[j]] for j in JOINTS])
            a = _action(policy, pose, rng)
            b.step(a)
            d.ctrl[:] = np.clip(d.qpos[qi[:2]] + a * ACTION_SCALE, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
            mujoco.mj_step(cap, d, nstep=N_SUBSTEPS)
            worst = np.maximum(worst, np.abs(np.array([b.data.qpos[b._qpos_idx[j]] for j in JOINTS]) - d.qpos[qi]))
    return {"policy": policy, "seeds": list(map(int, seeds)), "steps": steps,
            "max_abs_diff": dict(zip(JOINTS, map(float, worst)))}


def speed(batch: int = 1024, steps: int = 100) -> dict:
    """Control steps per second: MJX on ``batch`` episodes at once (first call excluded) vs one CPU backend."""
    import jax

    from modo_sim.physics.mujoco_backend import MujocoBackend

    sim = MjxPushT()
    sim.reset(_cpu_states(range(batch)))
    rng = np.random.default_rng(0)
    acts = rng.uniform(-1, 1, (steps, batch, 2))
    sim.step(acts[0])
    jax.block_until_ready(sim.data.qpos)          # compile
    t = time.perf_counter()
    for a in acts:
        sim.step(a)
    jax.block_until_ready(sim.data.qpos)
    mjx_rate = batch * steps / (time.perf_counter() - t)
    b = MujocoBackend()
    t = time.perf_counter()
    for a0 in acts[:, 0]:
        b.step(a0)
    cpu_rate = steps / (time.perf_counter() - t)
    return {"device": str(jax.devices()[0]), "batch": batch, "steps": steps,
            "mjx_episode_steps_per_s": mjx_rate, "cpu_one_process_steps_per_s": cpu_rate,
            "x64": bool(jax.config.jax_enable_x64)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--compare", action="store_true", help="CPU vs MJX on hold, random and chase (float64)")
    p.add_argument("--speed", action="store_true", help="time MJX batched stepping against one CPU backend")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--float32", action="store_true", help="keep JAX's default float32 (default here: float64)")
    p.add_argument("--out", type=Path, default=None, help="also write the results as JSON")
    a = p.parse_args(argv)
    jax, _ = _require()
    jax.config.update("jax_enable_x64", not a.float32)
    res: dict = {}
    if a.compare:
        res["compare"] = [compare(pol, steps=a.steps) for pol in ("hold", "random", "chase")]
        res["cylinder_vs_sphere"] = cylinder_vs_sphere(steps=a.steps)
    if a.speed:
        res["speed"] = speed(a.batch, a.steps)
    print(json.dumps(res, indent=2))
    if a.out:
        a.out.write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
