# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Template: a JAX / Flax world model behind Modo's world-model API.

The benchmark's API is plain NumPy in and out, so any framework works. This file is a small, complete example in
JAX with Flax (``flax.linen``): an MLP dynamics model that predicts the change of the 6-D pose from the current pose
and the delta action. Replace ``Dynamics`` and the state you carry with your own model.

* ``reset(frames, actions)`` reads the poses of the context frames with Modo's standard pose reader (the same for
  every image model, ``modo_sim.bench.pose_reader``), and returns them;
* ``step(action)`` runs one jitted model step and returns the next pose;
* ``reset_batch`` / ``step_batch`` do the same for many episodes at once (``batched = True``), so
  ``modo-eval --workers 1`` rolls out all start states of a policy together.

Train it on Modo episodes (``chunk_*/episode_*.npz`` with ``state`` and ``action``, e.g. ``clickpclick/modo-pusht``):

    python examples/jax_world_model.py train --data data/pusht_random --out jax_wm.msgpack --steps 5000

and score it from this folder (``modo-eval`` imports ``module:Class`` from the working folder):

    cd examples
    MODO_JAX_PARAMS=../jax_wm.msgpack modo-eval --world-model jax_world_model:JaxWorldModel --track quick

Needs ``pip install "jax[cpu]" flax optax`` (or the CUDA build of JAX). Without ``MODO_JAX_PARAMS`` the model starts
from fixed random weights, which is enough for ``python -m modo_sim.bench.check``. JAX is not a dependency of
modo-sim.
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax import serialization

POSE_IDX = [0, 1, 4, 5, 6, 7]
SCALE = np.array([0.02, 0.02, 0.005, 0.005, 0.02, 0.02], np.float32)   # typical one-step change of each pose part


class Dynamics(nn.Module):
    """Pose (6,) and delta action (2,) -> scaled change of the pose (6,)."""

    hidden: int = 128

    @nn.compact
    def __call__(self, pose, action):
        x = jnp.concatenate([pose, action], -1)
        x = nn.gelu(nn.Dense(self.hidden)(x))
        x = nn.gelu(nn.Dense(self.hidden)(x))
        return nn.Dense(6)(x)


def init_params(seed: int = 0, hidden: int = 128):
    return Dynamics(hidden).init(jax.random.PRNGKey(seed), jnp.zeros((1, 6)), jnp.zeros((1, 2)))


@partial(jax.jit, static_argnums=0)
def _next_pose(model: Dynamics, params, pose, action):
    """One batched model step: poses (B, 6), actions (B, 2) -> poses (B, 6) with a unit (cos, sin)."""
    nxt = pose + model.apply(params, pose, jnp.clip(action, -1.0, 1.0)) * SCALE
    yaw = nxt[:, 4:6] / jnp.maximum(jnp.linalg.norm(nxt[:, 4:6], axis=-1, keepdims=True), 1e-6)
    return nxt.at[:, 4:6].set(yaw)


class JaxWorldModel:
    """The benchmark adapter. Duck-typed: it does not need to subclass anything from modo-sim."""

    name = "jax_world_model"
    context = 2
    batched = True

    def __init__(self, params=None, hidden: int = 128) -> None:
        self.model = Dynamics(hidden)
        if params is None:
            params = init_params(0, hidden)
            path = os.environ.get("MODO_JAX_PARAMS")
            if path:
                params = serialization.from_bytes(params, Path(path).read_bytes())
        self.params = params

    # --- one episode --------------------------------------------------------------------------------------------
    def reset(self, frames, actions, states=None):
        return self.reset_batch(np.asarray(frames)[None], np.asarray(actions)[None])[0]

    def step(self, action):
        return self.step_batch(np.asarray(action, np.float32)[None])[0]

    # --- many episodes ------------------------------------------------------------------------------------------
    def reset_batch(self, frames, actions, states=None):
        from modo_sim.bench.pose_reader import read_pose

        out = []
        for ep in np.asarray(frames):
            poses, prev = [], None
            for f in ep:
                prev = read_pose(f, prev)
                poses.append(prev)
            out.append(np.stack(poses))
        out = np.stack(out).astype(np.float32)
        self.pose = jnp.asarray(out[:, -1])
        return out

    def step_batch(self, actions):
        self.pose = _next_pose(self.model, self.params, self.pose, jnp.asarray(actions, jnp.float32).reshape(-1, 2))
        return np.asarray(self.pose)


# --- training ------------------------------------------------------------------------------------------------------

def load_transitions(data: str | Path):
    """Poses, actions and next poses from Modo episodes (state and delta action arrays)."""
    P, A, N = [], [], []
    for p in sorted(Path(data).glob("chunk_*/episode_*.npz")):
        with np.load(p) as z:
            s, a = z["state"].astype(np.float32), z["action"].astype(np.float32)
        P.append(s[:-1, POSE_IDX])
        A.append(a)
        N.append(s[1:, POSE_IDX])
    if not P:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    return np.concatenate(P), np.concatenate(A), np.concatenate(N)


def train(data, out, steps: int = 5000, batch: int = 256, lr: float = 1e-3, seed: int = 0, hidden: int = 128,
          log=print):
    """Fit the dynamics to one-step pose changes with Adam; save the parameters (msgpack) and return them."""
    import optax

    P, A, N = load_transitions(data)
    target = (N - P) / SCALE
    model = Dynamics(hidden)
    params = init_params(seed, hidden)
    opt = optax.adam(lr)
    state = opt.init(params)

    @jax.jit
    def update(params, state, p, a, y):
        loss, grads = jax.value_and_grad(lambda q: jnp.mean((model.apply(q, p, a) - y) ** 2))(params)
        upd, state = opt.update(grads, state, params)
        return optax.apply_updates(params, upd), state, loss

    rng = np.random.default_rng(seed)
    losses = []
    for i in range(steps):
        idx = rng.integers(0, len(P), batch)
        params, state, loss = update(params, state, P[idx], A[idx], target[idx])
        losses.append(float(loss))
        if (i + 1) % max(1, steps // 5) == 0:
            log(f"step {i + 1}/{steps} loss {np.mean(losses[-50:]):.4f}")
    Path(out).write_bytes(serialization.to_bytes(params))
    return params, losses


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", default="jax_wm.msgpack")
    t.add_argument("--steps", type=int, default=5000)
    a = p.parse_args(argv)
    train(a.data, a.out, a.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
