# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Action-conditioned prediction error of a world model on a policy's own transitions (issue #430).

A cheap, rollout-free signal: give the world model a short window of a policy's real physics episode and the
action the policy really executed next, and measure how far its predicted pose is from the real one. The
model never acts in closed loop, so no policy runs inside imagination.

For an episode with states ``s_0..s_T``, rendered frames ``f_0..f_T`` and executed delta actions
``d_0..d_{T-1}``, a window starting at ``t`` gives the model the ``K = wm.context`` frames ``f_t..f_{t+K-1}``
and the ``K - 1`` actions between them (``reset``), then the next ``k`` real actions (``step``). The error is
taken at the last of those steps, against ``s_{t+K-1+k}``:

* ``block_cm``: distance between predicted and true block position, centimetres;
* ``yaw_deg``: absolute difference of the block's yaw, degrees (from the predicted cosine and sine);
* ``pusher_cm``: distance between predicted and true pusher position, centimetres.

Assumptions, stated so a reader can judge them:

* Only the API is used (``reset_batch`` and ``step_batch``), so any model works, including image models
  wrapped by ``FrameModel``. A model that declares ``privileged = True`` (the physics oracle) also receives
  the true context states, as in the benchmark.
* The actions are the executed delta actions of the physics episode (matched protocol), so the model sees
  exactly what physics executed.
* Windows come from the policy's own episodes, so a policy that keeps the block still gives the model little to
  get wrong. The error therefore mixes model quality with how much each policy moves the block; it is a
  ranking signal to be tested against physics (``benchmarks/baselines_table.py``), not a measure of policy
  quality by itself.
"""

from __future__ import annotations

import numpy as np

from modo_sim.bench.world_model_api import POSE_IDX, WorldModelAPI

FIELDS = ("block_cm", "yaw_deg", "pusher_cm")


def window_starts(n_steps: int, context: int, k: int, stride: int = 1) -> np.ndarray:
    """First frame index of every window that fits an episode of ``n_steps`` actions (``n_steps + 1`` states)."""
    if context < 1 or k < 1 or stride < 1:
        raise ValueError("context, k and stride must be at least 1")
    last = n_steps - (context - 1) - k   # the window needs context - 1 + k actions after its first frame
    return np.arange(0, last + 1, stride) if last >= 0 else np.zeros(0, dtype=int)


def _yaw(cos_sin: np.ndarray) -> np.ndarray:
    return np.arctan2(cos_sin[..., 1], cos_sin[..., 0])


def pose_errors(pred: np.ndarray, true_state: np.ndarray) -> dict[str, np.ndarray]:
    """Errors of predicted poses (N, 6) against true 11-D states (N, 11)."""
    true = np.asarray(true_state, np.float64)[:, POSE_IDX]
    pred = np.asarray(pred, np.float64)
    dyaw = np.angle(np.exp(1j * (_yaw(pred[:, 4:6]) - _yaw(true[:, 4:6]))))
    return {"block_cm": np.linalg.norm(pred[:, 2:4] - true[:, 2:4], axis=1) * 100,
            "yaw_deg": np.degrees(np.abs(dyaw)),
            "pusher_cm": np.linalg.norm(pred[:, :2] - true[:, :2], axis=1) * 100}


def episode_errors(wm: WorldModelAPI, frames: np.ndarray, deltas: np.ndarray, states: np.ndarray, k: int = 1,
                   stride: int = 1, batch: int = 256) -> dict[str, np.ndarray]:
    """``k``-step errors of every window of one episode; each field is an array with one value per window.

    ``frames`` (T+1, H, W, 3) uint8, ``deltas`` (T, 2) executed delta actions, ``states`` (T+1, 11)."""
    frames, deltas, states = np.asarray(frames), np.asarray(deltas, np.float32), np.asarray(states)
    if not (len(frames) == len(states) == len(deltas) + 1):
        raise ValueError(f"need T+1 frames and states for T actions; got {len(frames)}, {len(states)}, "
                         f"{len(deltas)}")
    K = int(wm.context)
    starts = window_starts(len(deltas), K, k, stride)
    out: dict[str, list[np.ndarray]] = {f: [] for f in FIELDS}
    priv = bool(getattr(wm, "privileged", False))
    for b0 in range(0, len(starts), batch):
        t = starts[b0: b0 + batch]
        win = t[:, None] + np.arange(K)[None]
        f_ctx = frames[win]
        a_ctx = deltas[t[:, None] + np.arange(K - 1)[None]] if K > 1 else np.zeros((len(t), 0, 2), np.float32)
        wm.reset_batch(f_ctx, a_ctx, states[win] if priv else None)
        pred = None
        for j in range(k):
            pred = wm.step_batch(deltas[t + K - 1 + j])
        errs = pose_errors(np.asarray(pred), states[t + K - 1 + k])
        for f in FIELDS:
            out[f].append(errs[f])
    return {f: (np.concatenate(v) if v else np.zeros(0)) for f, v in out.items()}


def summarise(per_episode: list[dict[str, np.ndarray]]) -> dict:
    """Mean and median of each field over every window of every episode, and the number of windows."""
    merged = {f: np.concatenate([e[f] for e in per_episode]) if per_episode else np.zeros(0) for f in FIELDS}
    n = int(len(merged["block_cm"]))
    if n == 0:
        raise ValueError("no windows: episodes are shorter than context + k")
    if not all(np.all(np.isfinite(v)) for v in merged.values()):
        raise ValueError("non-finite prediction error")
    return {"n_windows": n, **{f"{f}_mean": float(v.mean()) for f, v in merged.items()},
            **{f"{f}_median": float(np.median(v)) for f, v in merged.items()}}
