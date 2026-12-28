# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Importance-sampling and doubly robust off-policy evaluation (issue #468).

Estimators (numpy only), all on the scale of the fitted Q evaluation in ``benchmarks/fqe_baseline.py``: a
discounted mean reward, ``(1 - gamma) * sum_t gamma**t * r_t``, so values of a coverage reward stay in [0, 1].

* ``pdis``: per-decision importance sampling. The reward at step t is weighted by the product of the ratios of
  steps 0..t.
* ``wpdis``: weighted per-decision importance sampling. At every step the weights are normalised over the
  episodes, which trades a bias for much lower variance; a step at which every weight is zero adds nothing.
* ``dr``: per-decision doubly robust (Jiang and Li, 2016, "Doubly Robust Off-policy Value Evaluation for
  Reinforcement Learning", ICML): a value model's estimate at the start states plus the importance-weighted
  temporal-difference errors of that model along the logged episodes. With a deterministic target policy that
  never matches the logged actions every weight is zero and the estimate is the value model's (FQE's) own.

Ratios for the Push-T pool (``step_ratios``). The logged data of ``fqe_baseline.py`` come from two behaviour
policies with different kinds of action distribution:

* ``random`` picks a position target uniformly within 0.06 (normalised units) of the pusher in each axis. Unless
  the target is clipped at the workspace edge, the executed delta action is uniform on a square of half-width
  ``RANDOM_DELTA_HALF_WIDTH`` (a density). A clipped target puts probability mass on the edge (an atom per axis).
* the scripted expert without noise is deterministic: its logged action is an atom of probability 1.

Target policies: ``random`` (the same mechanism as the behaviour), the expert with noise ``eps`` (probability
``1 - eps`` on the expert's action, ``eps`` spread uniformly over the delta square [-1, 1]^2, density 1/4), and
deterministic policies (Diffusion Policy checkpoints, the noise-free expert, ``hold``: an atom on their action).
A ratio is a ratio of densities when the logged action came from a density and a ratio of atom masses when it
came from an atom; a continuous part has no mass at an atom and an atom has no density. So:

=========================  ===================================  ==================================
target                     random behaviour, unclipped action   expert behaviour (atom)
=========================  ===================================  ==================================
random                     1 (the same policy; also clipped)    0
expert, noise eps          eps / 4 * (2 * half-width)^2         1 - eps if its action matches, else 0
deterministic              0                                    1 if its action matches, else 0
=========================  ===================================  ==================================

Two behaviour policies whose trajectories have no common support (a density and an atom) are combined with the
balance heuristic of multiple importance sampling: an episode's weight is divided once by its behaviour policy's
share of the logged episodes (``group_weights``), so each estimator uses all episodes.

What this can and cannot estimate. Importance sampling is unbiased for a target only on the trajectories (for
the per-decision estimators: trajectory prefixes) that one behaviour policy alone could have produced. ``random``
is fully covered by the random behaviour. A noisy expert's prefix is covered only while it is all noise (by the
random behaviour) or all expert actions (by the expert behaviour); a prefix that mixes the two has no support, so
importance sampling underestimates noisy experts, more so the longer the horizon. A deterministic policy other
than the logged expert is not covered at all: its importance-sampling estimate is 0 and its weighted estimate
is undefined (0 here). Doubly robust estimates keep the value model's answer where the weights vanish.
"""

from __future__ import annotations

import numpy as np

WORKSPACE_LIMIT = 0.315      # metres, as modo_sim.physics.mujoco_backend
ACTION_SCALE = 0.02          # metres per unit delta action, as modo_sim.physics.mujoco_backend
RANDOM_NORM_HALF_WIDTH = 0.06                                               # RandomPolicy, normalised units
RANDOM_DELTA_HALF_WIDTH = RANDOM_NORM_HALF_WIDTH * WORKSPACE_LIMIT / ACTION_SCALE   # 0.945 delta units
BEHAVIOURS = ("random", "deterministic")


def _check(R: np.ndarray, W: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    R, W = np.asarray(R, np.float64), np.asarray(W, np.float64)
    if R.ndim != 2 or R.shape != W.shape or R.size == 0:
        raise ValueError(f"rewards and ratios must be (episodes, steps) arrays of one shape; got {R.shape}, {W.shape}")
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(W))) or np.any(W < 0):
        raise ValueError("rewards must be finite and ratios finite and non-negative")
    return R, W


def cumulative(W: np.ndarray) -> np.ndarray:
    """Products of the ratios of steps 0..t, (episodes, steps)."""
    return np.cumprod(np.asarray(W, np.float64), axis=1)


def pdis(R, W, gamma: float) -> float:
    """Per-decision importance sampling estimate of the discounted mean reward."""
    R, W = _check(R, W, gamma)
    disc = gamma ** np.arange(R.shape[1])
    return float((1 - gamma) * np.mean((cumulative(W) * R) @ disc))


def wpdis(R, W, gamma: float) -> float:
    """Weighted per-decision importance sampling estimate of the discounted mean reward."""
    R, W = _check(R, W, gamma)
    C = cumulative(W)
    tot = C.sum(0)
    step = np.divide((C * R).sum(0), tot, out=np.zeros(R.shape[1]), where=tot > 0)
    return float((1 - gamma) * step @ gamma ** np.arange(R.shape[1]))


def dr(R, W, Q, V_next, v_start, gamma: float) -> float:
    """Per-decision doubly robust estimate.

    ``Q`` (episodes, steps): the value model at the logged state and action; ``V_next`` (episodes, steps): the
    value model's expected value under the target policy at the next state; ``v_start``: its value at the start
    states (a number, or one per episode). The value model is on the scale of the estimates (discounted mean
    reward), so the temporal-difference error is ``(1 - gamma) * r + gamma * V(s') - Q(s, a)``."""
    R, W = _check(R, W, gamma)
    Q, V_next = np.asarray(Q, np.float64), np.asarray(V_next, np.float64)
    if Q.shape != R.shape or V_next.shape != R.shape or not (np.all(np.isfinite(Q)) and np.all(np.isfinite(V_next))):
        raise ValueError("Q and V_next must be finite and shaped like the rewards")
    td = (1 - gamma) * R + gamma * V_next - Q
    corr = (cumulative(W) * td) @ gamma ** np.arange(R.shape[1])
    return float(np.mean(np.asarray(v_start, np.float64)) + corr.mean())


def effective_sample_size(W) -> np.ndarray:
    """Kish's effective number of episodes at each step, ``(sum w)^2 / sum w^2`` of the cumulative weights."""
    C = cumulative(W)
    sq = (C ** 2).sum(0)
    return np.divide(C.sum(0) ** 2, sq, out=np.zeros(C.shape[1]), where=sq > 0)


def random_clipped(states: np.ndarray, deltas: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """True where a logged random action's position target was clipped at the workspace edge (an atom)."""
    target = np.asarray(states, np.float64)[..., :2] + np.asarray(deltas, np.float64) * ACTION_SCALE
    return np.any(np.abs(target) >= WORKSPACE_LIMIT - tol, axis=-1) | np.any(np.abs(deltas) >= 1 - tol, axis=-1)


def step_ratios(target: dict, behaviour: str, deltas: np.ndarray, clipped: np.ndarray | None = None,
                tol: float = 1e-5) -> np.ndarray:
    """Ratio of target to behaviour probability of each logged delta action, (steps,) or (episodes, steps).

    ``target``: ``{"kind": "random"}``, ``{"kind": "expert", "eps": e, "det": actions}`` or
    ``{"kind": "deterministic", "det": actions}``, with ``det`` the target's own action at each logged state
    (shaped like ``deltas``). ``behaviour``: ``"random"`` (needs ``clipped``) or ``"deterministic"``."""
    deltas = np.asarray(deltas, np.float64)
    shape = deltas.shape[:-1]
    kind = target["kind"]
    if behaviour not in BEHAVIOURS:
        raise ValueError(f"behaviour must be one of {BEHAVIOURS}, got {behaviour!r}")
    if kind not in ("random", "expert", "deterministic"):
        raise ValueError(f"unknown target kind {kind!r}")
    eps = float(target.get("eps", 0.0))
    if not 0 <= eps <= 1:
        raise ValueError("eps must be in [0, 1]")
    if behaviour == "random":
        if clipped is None:
            raise ValueError("a random behaviour needs the clipped mask (random_clipped)")
        clipped = np.broadcast_to(np.asarray(clipped, bool), shape)
        if kind == "random":
            return np.ones(shape)
        if kind == "deterministic":
            return np.zeros(shape)
        ratio = eps / 4.0 * (2 * RANDOM_DELTA_HALF_WIDTH) ** 2       # uniform [-1,1]^2 noise vs the random square
        return np.where(clipped, 0.0, ratio)
    # deterministic behaviour: the logged action is an atom
    if kind == "random":
        return np.zeros(shape)
    det = np.asarray(target["det"], np.float64)
    if det.shape != deltas.shape:
        raise ValueError(f"target actions {det.shape} must be shaped like the logged actions {deltas.shape}")
    match = np.max(np.abs(det - deltas), axis=-1) <= tol
    return np.where(match, 1.0 - eps if kind == "expert" else 1.0, 0.0)


def group_weights(W: np.ndarray, fraction: float) -> np.ndarray:
    """Divide each episode's weight once by its behaviour policy's share of the episodes (balance heuristic)."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    W = np.array(W, np.float64)
    W[:, 0] /= fraction
    return W


__all__ = ["BEHAVIOURS", "RANDOM_DELTA_HALF_WIDTH", "cumulative", "dr", "effective_sample_size", "group_weights",
           "pdis", "random_clipped", "step_ratios", "wpdis"]
