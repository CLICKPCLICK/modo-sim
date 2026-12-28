# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""[EXPERIMENTAL] Linear (ridge) and k-nearest-neighbour state dynamics: world models with no deep learning (#431).

These are lower bounds. If a ridge regression or a nearest-neighbour lookup on states ranks policies about as
well as a trained network, the benchmark does not need deep models to be passed; if they rank far worse, the gap
is what the deep models buy.

Both models predict the change of the 11-D state over one 20 ms step from the state and the delta action, and
are fitted on Modo episodes (``chunk_*/episode_*.npz`` from ``training/generate_dataset.py``) with numpy only:

* ``ridge``: one linear map with an unregularised bias, fitted in closed form on standardised inputs
  (regularisation ``alpha``);
* ``knn``: the mean change of the ``k`` nearest training transitions in standardised input space (Euclidean,
  brute force, so the stored training set is the model).

Two input variants (``features``):

* ``raw``: the state and action as stored, in the world frame (13 inputs, 11 outputs);
* ``block``: everything expressed in the block's frame (pusher position relative to the block, pusher and block
  velocities, yaw rate and the action, rotated by minus the block yaw; 9 inputs). The outputs are the changes of
  pusher position and velocity, block position and velocity (rotated the same way), yaw and yaw rate (10
  outputs). Pushing is the same wherever the block is and however it is turned, so this variant can reuse a
  transition seen in one place for every other place. The walls of the workspace break that symmetry, so it is
  an approximation near them.

Adapters:

* ``SimpleDynamicsWM`` (image track, not privileged): the start state is read from the context frames with the
  standard pose reader, velocities by finite difference over the last two frames, as ``EnsembleDynamicsWM`` does;
* ``SimpleDynamicsStateWM`` (state track): starts from the last true context state.

    python training/generate_dataset.py --policy random --episodes 1000 --out data/pusht_random
    python training/train_simple_dynamics.py --model knn --features block --data data/pusht_random \\
        --out runs/simple/knn_block.npz
    MODO_SIMPLE_DYNAMICS_CKPT=runs/simple/knn_block.npz \\
        modo-eval --track quick --world-model modo_sim.neural.simple_dynamics:SimpleDynamicsWM
    MODO_SIMPLE_DYNAMICS_CKPT=runs/simple/knn_block.npz \\
        modo-eval --track quick-state --world-model modo_sim.neural.simple_dynamics:SimpleDynamicsStateWM

Checkpoints are plain ``.npz`` files of arrays (no pickled objects), loaded with ``allow_pickle=False``.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import numpy as np

from modo_sim.bench.world_model_api import POSE_IDX, WorldModelAPI

DT = 0.02
MODELS = ("ridge", "knn")
FEATURES = ("raw", "block")
CKPT_ENV = "MODO_SIMPLE_DYNAMICS_CKPT"


# ---------------------------------------------------------------------------------------------------- features
def _rot(v: np.ndarray, c: np.ndarray, s: np.ndarray, inverse: bool) -> np.ndarray:
    """Rotate 2-D vectors ``v`` (N, 2) by the yaw with cosine ``c`` and sine ``s`` (N,), or by minus it."""
    if inverse:
        c, s = c, -s
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1)


def _cs(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.maximum(np.hypot(S[:, 6], S[:, 7]), 1e-9)
    return S[:, 6] / n, S[:, 7] / n


def inputs(S: np.ndarray, A: np.ndarray, features: str) -> np.ndarray:
    """Model inputs for states (N, 11) and delta actions (N, 2)."""
    S, A = np.asarray(S, np.float64), np.asarray(A, np.float64)
    if features == "raw":
        return np.concatenate([S, A], 1)
    if features == "block":
        c, s = _cs(S)
        return np.concatenate([_rot(S[:, 0:2] - S[:, 4:6], c, s, True), _rot(S[:, 2:4], c, s, True),
                               _rot(S[:, 8:10], c, s, True), S[:, 10:11], _rot(A, c, s, True)], 1)
    raise ValueError(f"features must be one of {FEATURES}, got {features!r}")


def targets(S: np.ndarray, S1: np.ndarray, features: str) -> np.ndarray:
    """Training targets: the change from ``S`` to ``S1`` (N, 11), in the frame of ``features``."""
    S, S1 = np.asarray(S, np.float64), np.asarray(S1, np.float64)
    if features == "raw":
        return S1 - S
    if features == "block":
        c, s = _cs(S)
        c1, s1 = _cs(S1)
        dyaw = np.arctan2(s1 * c - c1 * s, c1 * c + s1 * s)
        return np.concatenate([_rot(S1[:, 0:2] - S[:, 0:2], c, s, True), _rot(S1[:, 2:4] - S[:, 2:4], c, s, True),
                               _rot(S1[:, 4:6] - S[:, 4:6], c, s, True), dyaw[:, None],
                               _rot(S1[:, 8:10] - S[:, 8:10], c, s, True), (S1[:, 10] - S[:, 10])[:, None]], 1)
    raise ValueError(f"features must be one of {FEATURES}, got {features!r}")


def apply(S: np.ndarray, Y: np.ndarray, features: str) -> np.ndarray:
    """Next states from states (N, 11) and predicted changes ``Y``; the inverse of ``targets``."""
    S, Y = np.asarray(S, np.float64), np.asarray(Y, np.float64)
    if features == "raw":
        nxt = S + Y
    elif features == "block":
        c, s = _cs(S)
        yaw = np.arctan2(s, c) + Y[:, 6]
        nxt = np.empty_like(S)
        nxt[:, 0:2] = S[:, 0:2] + _rot(Y[:, 0:2], c, s, False)
        nxt[:, 2:4] = S[:, 2:4] + _rot(Y[:, 2:4], c, s, False)
        nxt[:, 4:6] = S[:, 4:6] + _rot(Y[:, 4:6], c, s, False)
        nxt[:, 6], nxt[:, 7] = np.cos(yaw), np.sin(yaw)
        nxt[:, 8:10] = S[:, 8:10] + _rot(Y[:, 7:9], c, s, False)
        nxt[:, 10] = S[:, 10] + Y[:, 9]
    else:
        raise ValueError(f"features must be one of {FEATURES}, got {features!r}")
    n = np.maximum(np.hypot(nxt[:, 6], nxt[:, 7]), 1e-9)
    nxt[:, 6] /= n
    nxt[:, 7] /= n
    return nxt


# ---------------------------------------------------------------------------------------------------- fitting
def load_episodes(data: str | Path, max_episodes: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """(states (T+1, 11), delta actions (T, 2)) of every Modo episode under ``data``, in file order."""
    out = []
    for p in sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]:
        with np.load(p) as z:
            out.append((z["state"].astype(np.float64), z["action"].astype(np.float64)))
    if not out:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    return out


def transitions(episodes, features: str) -> tuple[np.ndarray, np.ndarray]:
    """Stacked inputs and targets of all one-step transitions of ``episodes``."""
    X = [inputs(S[:-1], A, features) for S, A in episodes]
    Y = [targets(S[:-1], S[1:], features) for S, A in episodes]
    return np.concatenate(X), np.concatenate(Y)


def fit(X: np.ndarray, Y: np.ndarray, model: str, features: str, alpha: float = 1e-3, k: int = 8,
        max_transitions: int | None = None, seed: int = 0) -> dict[str, np.ndarray]:
    """Fit a model on inputs ``X`` and targets ``Y``; returns the arrays a checkpoint stores."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if features not in FEATURES:
        raise ValueError(f"features must be one of {FEATURES}, got {features!r}")
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    if len(X) != len(Y) or len(X) == 0:
        raise ValueError(f"need the same, non-zero number of inputs and targets; got {len(X)} and {len(Y)}")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
        raise ValueError("non-finite training data")
    if max_transitions is not None and len(X) > max_transitions:
        keep = np.sort(np.random.default_rng(seed).choice(len(X), max_transitions, replace=False))
        X, Y = X[keep], Y[keep]
    x_mu, x_sd = X.mean(0), X.std(0)
    x_sd = np.where(x_sd > 1e-9, x_sd, 1.0)
    Xn = (X - x_mu) / x_sd
    meta = {"model": np.array(model), "features": np.array(features), "x_mu": x_mu, "x_sd": x_sd,
            "n_transitions": np.array(len(X))}
    if model == "ridge":
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        Xa = np.concatenate([Xn, np.ones((len(Xn), 1))], 1)
        reg = alpha * len(Xn) * np.eye(Xa.shape[1])
        reg[-1, -1] = 0.0                                                   # the bias is not regularised
        W = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y)
        return {**meta, "W": W, "alpha": np.array(float(alpha))}
    if k < 1 or k > len(Xn):
        raise ValueError(f"k must be between 1 and the number of transitions ({len(Xn)}), got {k}")
    return {**meta, "X": Xn.astype(np.float32), "Y": Y.astype(np.float32), "k": np.array(int(k))}


def predict(params: dict[str, np.ndarray], X: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Predicted targets for inputs ``X`` (N, F) with fitted ``params``."""
    Xn = (np.asarray(X, np.float64) - params["x_mu"]) / params["x_sd"]
    if str(params["model"]) == "ridge":
        return np.concatenate([Xn, np.ones((len(Xn), 1))], 1) @ params["W"]
    T, Ty, k = params["X"], params["Y"], int(params["k"])
    t2 = np.einsum("nf,nf->n", T, T)
    out = np.empty((len(Xn), Ty.shape[1]))
    for i in range(0, len(Xn), chunk):
        q = Xn[i:i + chunk].astype(np.float32)
        d2 = t2[None] - 2 * q @ T.T + np.einsum("nf,nf->n", q, q)[:, None]    # squared distances (b, N)
        nn = np.argpartition(d2, k - 1, axis=1)[:, :k] if k < len(T) else np.broadcast_to(np.arange(len(T)),
                                                                                          (len(q), len(T)))
        out[i:i + chunk] = Ty[nn].mean(1)
    return out


def save(params: dict[str, np.ndarray], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = dict(params)
    with open(path, "wb") as f:
        np.savez_compressed(f, **arrays)


def load(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        params = {key: z[key] for key in z.files}
    if str(params.get("model")) not in MODELS or str(params.get("features")) not in FEATURES:
        raise ValueError(f"{path} is not a checkpoint from training/train_simple_dynamics.py")
    return params


def one_step_error(params: dict[str, np.ndarray], episodes) -> dict[str, float]:
    """Mean one-step error of next-state prediction on ``episodes``: block and pusher position (cm), yaw (deg)."""
    feats = str(params["features"])
    S = np.concatenate([e[0][:-1] for e in episodes])
    S1 = np.concatenate([e[0][1:] for e in episodes])
    A = np.concatenate([e[1] for e in episodes])
    P = apply(S, predict(params, inputs(S, A, feats)), feats)
    dyaw = np.arctan2(P[:, 7] * S1[:, 6] - P[:, 6] * S1[:, 7], P[:, 6] * S1[:, 6] + P[:, 7] * S1[:, 7])
    return {"block_cm": float(np.linalg.norm(P[:, 4:6] - S1[:, 4:6], axis=1).mean() * 100),
            "pusher_cm": float(np.linalg.norm(P[:, 0:2] - S1[:, 0:2], axis=1).mean() * 100),
            "yaw_deg": float(np.degrees(np.abs(dyaw)).mean()), "n_transitions": int(len(S))}


# ---------------------------------------------------------------------------------------------------- adapters
def state_from_poses(p: np.ndarray) -> np.ndarray:
    """11-D state from context poses (K, 6): the last pose, velocities by finite difference over the last two."""
    p = np.asarray(p, np.float64)
    s = np.zeros(11)
    s[POSE_IDX] = p[-1]
    if len(p) >= 2:
        s[2:4] = (p[-1, :2] - p[-2, :2]) / DT
        s[8:10] = (p[-1, 2:4] - p[-2, 2:4]) / DT
        d = np.arctan2(p[-1, 5], p[-1, 4]) - np.arctan2(p[-2, 5], p[-2, 4])
        s[10] = np.arctan2(np.sin(d), np.cos(d)) / DT
    return s


class SimpleDynamicsWM(WorldModelAPI):
    """Ridge or k-NN state dynamics, started from the poses read from the context frames."""

    name = "simple_dynamics"
    context = 2
    batched = True

    def __init__(self, ckpt: str | Path | None = None) -> None:
        ckpt = ckpt or os.environ.get(CKPT_ENV)
        if not ckpt:
            raise RuntimeError(f"set {CKPT_ENV} to a checkpoint made by training/train_simple_dynamics.py")
        self.params = load(ckpt)
        self.model, self.features = str(self.params["model"]), str(self.params["features"])
        self.name = f"{self.model}_dynamics_{self.features}"
        self.S = np.zeros((0, 11))

    def __deepcopy__(self, memo):
        """Copies share the fitted arrays (read-only); only the imagined state is copied."""
        new = copy.copy(self)
        new.S = self.S.copy()
        return new

    def _start(self, frames, states) -> tuple[np.ndarray, np.ndarray]:
        from modo_sim.bench.pose_reader import read_pose

        poses, prev = [], None
        for f in frames:
            prev = read_pose(np.asarray(f), prev)
            poses.append(prev)
        p = np.stack(poses)
        return state_from_poses(p), p

    def reset_batch(self, frames, actions, states=None):
        starts = [self._start(frames[b], None if states is None else states[b]) for b in range(len(frames))]
        self.S = np.stack([s for s, _ in starts])
        return np.stack([p for _, p in starts]).astype(np.float32)

    def step_batch(self, actions):
        a = np.clip(np.asarray(actions, np.float64).reshape(len(self.S), 2), -1, 1)
        self.S = apply(self.S, predict(self.params, inputs(self.S, a, self.features)), self.features)
        return self.S[:, POSE_IDX].astype(np.float32)

    def reset(self, frames, actions, states=None):
        return self.reset_batch(np.asarray(frames)[None], np.asarray(actions)[None],
                                None if states is None else np.asarray(states)[None])[0]

    def step(self, action):
        return self.step_batch(np.asarray(action)[None])[0]


class SimpleDynamicsStateWM(SimpleDynamicsWM):
    """[EXPERIMENTAL] The same models on the state track: started from the last true context state (11-D)."""

    state_context = True

    def __init__(self, ckpt: str | Path | None = None) -> None:
        super().__init__(ckpt)
        self.name = f"{self.model}_dynamics_{self.features}_state"

    def _start(self, frames, states):
        if states is None:
            raise ValueError("SimpleDynamicsStateWM reads the context states: run it on a state track "
                             "(modo-eval --track quick-state or mixed-state)")
        s = np.asarray(states, np.float64)
        return s[-1].copy(), s[:, POSE_IDX].copy()


__all__ = ["FEATURES", "MODELS", "SimpleDynamicsStateWM", "SimpleDynamicsWM", "apply", "fit", "inputs", "load",
           "load_episodes", "one_step_error", "predict", "save", "targets", "transitions"]
