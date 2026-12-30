# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check a world model against the Fidelity Benchmark API in seconds, before a long scoring run.

    python benchmarks/check_world_model.py --world-model my_package.my_module:MyModel
    python benchmarks/check_world_model.py --world-model runs/world_model/wm.pt --env-id ModoPushL-v0

It builds the model with the same loader as ``fidelity.py`` and, on a few real episodes:

1. checks ``name``, ``context`` and ``privileged``;
2. calls ``reset`` with ``context`` real 128 x 128 frames and checks the shape ``(context, 6)``,
   finite values and that ``(cos, sin)`` of the yaw has unit length;
3. calls ``step`` with delta actions in ``[-1, 1]^2`` and checks shape ``(6,)`` and finite values;
4. compares the poses read from the context frames with the true poses, in cm and degrees
   (a unit, axis or sign mistake shows up as a large error);
5. times ``step`` and estimates how long one Fidelity track would take;
6. batch parity: ``reset_batch``/``step_batch`` give the same per-step poses as ``reset``/``step``
   (``fidelity.py --batch`` and the leaderboard use the batched path);
7. determinism: the same inputs twice give the same poses;
8. action response: different actions give different pusher poses (a frozen model ignores them).

Checks 6 to 8 print ``PASS`` or ``FAIL`` with a one-line reason; ``--skip-extra`` leaves them out.

Exit code 0 when every hard check passes, 1 otherwise. A batch-parity mismatch is a hard failure, because
batched scores would then differ from the reference ones. Large read-out errors, non-determinism and no response
to actions are warnings: a model may read poses less precisely, sample on purpose, or be a frozen baseline.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from modo_sim.bench.fidelity import RandomPolicy, run_ground_truth
from modo_sim.bench.world_model_api import POSE_IDX, load_world_model

WARN_POS_CM, WARN_YAW_DEG = 2.0, 10.0
PARITY_ATOL = 1e-4      # batched vs single-episode poses (m, unit vector); float32 batching may round differently
SAME_ATOL = 1e-6        # the same inputs twice
RESPONSE_MIN = 1e-6     # smallest pusher-pose difference that counts as responding to the actions


def _rollout(wm, frames, a_ctx, states, actions) -> np.ndarray:
    """Poses (1 + len(actions), 6): the newest context pose, then one per step."""
    read = np.asarray(wm.reset(frames, a_ctx, states), np.float64)
    return np.stack([read[-1]] + [np.asarray(wm.step(np.asarray(a, np.float32)), np.float64) for a in actions])


def batch_parity(wm, episodes: list) -> tuple[bool | None, str]:
    """``reset_batch``/``step_batch`` against ``reset``/``step`` on the same episodes; None when not available."""
    if not (callable(getattr(wm, "reset_batch", None)) and callable(getattr(wm, "step_batch", None))):
        return None, "no reset_batch/step_batch (the benchmark wraps the model one episode at a time)"
    if len(episodes) < 2:
        return None, "needs at least 2 episodes"
    single = [_rollout(wm, *ep) for ep in episodes]
    F = np.stack([ep[0] for ep in episodes])
    A = np.stack([ep[1] for ep in episodes])
    S = np.stack([ep[2] for ep in episodes]) if episodes[0][2] is not None else None
    read = np.asarray(wm.reset_batch(F, A, S), np.float64)
    if read.shape != (len(episodes), F.shape[1], 6):
        return False, f"reset_batch returned shape {read.shape}, expected {(len(episodes), F.shape[1], 6)}"
    steps = [read[:, -1]]
    for t in range(len(episodes[0][3])):
        acts = np.stack([ep[3][t] for ep in episodes]).astype(np.float32)
        P = np.asarray(wm.step_batch(acts), np.float64)
        if P.shape != (len(episodes), 6):
            return False, f"step_batch returned shape {P.shape}, expected {(len(episodes), 6)}"
        steps.append(P)
    batched = np.stack(steps, 1)
    err = np.abs(batched - np.stack(single))
    if not np.all(np.isfinite(err)) or err.max() > PARITY_ATOL:
        b, t = (int(v) for v in np.unravel_index(np.nanargmax(np.where(np.isfinite(err), err, np.inf).max(axis=2)), err.shape[:2]))
        return False, (f"episode {b} differs at step {t} (max {float(np.nan_to_num(err[b, t], nan=np.inf).max()):.2g}"
                       " > " f"{PARITY_ATOL:g}); state shared between episodes or between batch slots?")
    return True, f"{len(episodes)} episodes x {len(steps) - 1} steps agree within {PARITY_ATOL:g}"


def model_velocity(wm, episodes: list) -> tuple[bool, str]:
    """For a model with ``predicts_velocity``: ``velocity()`` gives 5 finite numbers after each step, and
    ``velocity_batch()`` (if the model has a native batch) agrees with it episode by episode."""
    single = []
    for frames, a_ctx, states, actions in episodes:
        wm.reset(frames, a_ctx, states)
        vs = []
        for a in actions:
            wm.step(np.asarray(a, np.float32))
            v = np.asarray(wm.velocity(), np.float64)
            if v.shape != (5,):
                return False, f"velocity() returned shape {v.shape}, expected (5,): pusher vx, vy, block vx, vy, yaw rate"
            if not np.all(np.isfinite(v)):
                return False, "velocity() returned non-finite values"
            vs.append(v)
        single.append(np.stack(vs))
    if not (len(episodes) >= 2 and callable(getattr(wm, "reset_batch", None))
            and callable(getattr(wm, "step_batch", None))):
        return True, "velocity() gives 5 finite numbers per step (batch not checked)"
    F = np.stack([ep[0] for ep in episodes])
    A = np.stack([ep[1] for ep in episodes])
    S = None if episodes[0][2] is None else np.stack([ep[2] for ep in episodes])
    acts = np.stack([ep[3] for ep in episodes])
    wm.reset_batch(F, A, S)
    batched = []
    for t in range(acts.shape[1]):
        wm.step_batch(acts[:, t])
        v = np.asarray(wm.velocity_batch(), np.float64)
        if v.shape != (len(episodes), 5):
            return False, f"velocity_batch() returned shape {v.shape}, expected ({len(episodes)}, 5)"
        batched.append(v)
    err = np.abs(np.stack(batched, 1) - np.stack(single))
    if not np.all(np.isfinite(err)) or err.max() > PARITY_ATOL * 100:
        return False, f"velocity_batch() differs from velocity() by up to {float(np.nanmax(err)):.2g}"
    return True, "velocity() and velocity_batch() give 5 finite numbers per step and agree"


def determinism(wm, episode) -> tuple[bool, str]:
    """The same reset and actions twice must give the same poses."""
    a, b = _rollout(wm, *episode), _rollout(wm, *episode)
    err = float(np.nan_to_num(np.abs(a - b), nan=np.inf).max())
    if err > SAME_ATOL:
        t = int(np.argmax(np.nan_to_num(np.abs(a - b), nan=np.inf).max(axis=1)))
        return False, f"two runs with the same inputs differ by {err:.2g} at step {t} (random sampling or leftover state?)"
    return True, f"two runs with the same inputs agree within {SAME_ATOL:g}"


def action_response(wm, episode) -> tuple[bool, str]:
    """Opposite action sequences from the same context must move the pusher differently."""
    frames, a_ctx, states, actions = episode
    acts = np.asarray(actions, np.float32)
    acts = np.where(np.abs(acts) < 0.2, 0.5, acts)          # no near-zero actions: the two runs must differ
    a, b = _rollout(wm, frames, a_ctx, states, acts), _rollout(wm, frames, a_ctx, states, -acts)
    d = float(np.abs(a[1:, 0:2] - b[1:, 0:2]).max())
    if not d > RESPONSE_MIN:
        return False, f"opposite actions give the same pusher poses (max difference {d:.2g} m): the model ignores actions"
    return True, f"opposite actions move the pusher apart (up to {d * 100:.1f} cm)"


def check(spec: str, env_id: str = "ModoPushT-v0", episodes: int = 3, steps: int = 30, track_policies: int = 10,
          track_seeds: int = 30, horizon: int = 150, extra: bool = True) -> dict:
    """Run every check and return a report; ``report['ok']`` is False if a hard check failed."""
    rep: dict = {"world_model": spec, "env_id": env_id, "errors": [], "warnings": []}

    def fail(msg: str) -> None:
        """Record a hard failure."""
        rep["errors"].append(msg)

    wm = load_world_model(spec, env_id=env_id)
    K = getattr(wm, "context", None)
    if not isinstance(getattr(wm, "name", None), str) or not wm.name:
        fail("`name` must be a non-empty string")
    if not isinstance(K, (int, np.integer)) or K < 1:
        fail(f"`context` must be a positive int, got {K!r}")
        rep["ok"] = False
        return rep
    if not isinstance(getattr(wm, "privileged", False), (bool, np.bool_)):
        fail("`privileged` must be a bool")
    if not isinstance(getattr(wm, "predicts_velocity", False), (bool, np.bool_)):
        fail("`predicts_velocity` must be a bool")
    rep.update(name=wm.name, context=int(K), privileged=bool(wm.privileged))
    if getattr(wm, "predicts_velocity", False):   # only then: other models' reports are unchanged
        rep["velocity_source"] = "model"

    pos_err, yaw_err, step_times, eps = [], [], [], []
    rng = np.random.default_rng(0)
    for ep in range(episodes):
        seed = 300_000 + ep
        states, frames, _, deltas, _ = run_ground_truth(RandomPolicy(), seed, int(K + steps), int(K), True, env_id=env_id)
        if frames.shape[1:] != (128, 128, 3) or frames.dtype != np.uint8:
            fail(f"unexpected benchmark frames {frames.shape} {frames.dtype}")
        a_ctx = np.asarray(deltas[:K - 1], np.float32).reshape(K - 1, 2)
        read = np.asarray(wm.reset(frames[:K], a_ctx, states[:K] if wm.privileged else None))
        if read.shape != (K, 6):
            fail(f"reset() returned shape {read.shape}, expected ({K}, 6)")
            break
        if not np.all(np.isfinite(read)):
            fail("reset() returned non-finite values")
            break
        norm = np.linalg.norm(read[:, 4:6], axis=1)
        if np.any(np.abs(norm - 1) > 0.15):
            fail(f"reset(): (cos, sin) of the yaw should have unit length, got norms {np.round(norm, 3).tolist()}")
        true = states[:K][:, POSE_IDX]
        pos_err.append(np.linalg.norm(read[:, 2:4] - true[:, 2:4], axis=1).mean() * 100)
        yaw_err.append(np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(read[:, 5], read[:, 4]) - np.arctan2(true[:, 5], true[:, 4])))))).mean())
        ep_actions = []
        for t in range(steps):
            a = deltas[K - 1 + t] if t % 2 == 0 else rng.uniform(-1, 1, 2).astype(np.float32)
            ep_actions.append(np.asarray(a, np.float32))
            t0 = time.perf_counter()
            p = np.asarray(wm.step(np.asarray(a, np.float32)))
            step_times.append(time.perf_counter() - t0)
            if p.shape != (6,):
                fail(f"step() returned shape {p.shape}, expected (6,)")
                break
            if not np.all(np.isfinite(p)):
                fail(f"step() returned non-finite values at step {t}")
                break
        if rep["errors"]:
            break
        eps.append((frames[:K], a_ctx, states[:K] if wm.privileged else None, np.stack(ep_actions)))

    if pos_err:
        rep["readout_t_pos_err_cm"] = round(float(np.mean(pos_err)), 3)
        rep["readout_t_yaw_err_deg"] = round(float(np.mean(yaw_err)), 3)
        if rep["readout_t_pos_err_cm"] > WARN_POS_CM:
            rep["warnings"].append(f"T position read from the context frames is {rep['readout_t_pos_err_cm']:.1f} cm off: "
                                   "check units (metres) and axes")
        if rep["readout_t_yaw_err_deg"] > WARN_YAW_DEG:
            rep["warnings"].append(f"T yaw read from the context frames is {rep['readout_t_yaw_err_deg']:.1f} deg off: "
                                   "check the yaw sign and the (cos, sin) order")
    if step_times:
        ms = float(np.median(step_times)) * 1000
        rep["step_ms"] = round(ms, 3)
        # Fidelity runs each policy twice in the world model (closed loop and replay) per seed.
        rep["estimated_track_minutes_wm_only"] = round(ms / 1000 * horizon * 2 * track_seeds * track_policies / 60, 1)
    if extra and eps and not rep["errors"]:
        rep["checks"] = {}
        checks = [("batch_parity", lambda: batch_parity(wm, eps), True),
                  ("determinism", lambda: determinism(wm, eps[0]), False),
                  ("action_response", lambda: action_response(wm, eps[0]), False)]
        if getattr(wm, "predicts_velocity", False):
            checks.append(("model_velocity", lambda: model_velocity(wm, eps), True))
        for name, fn, hard in checks:
            try:
                ok, why = fn()
            except Exception as e:  # noqa: BLE001  a crash in the model is a failed check, not a crash of the tool
                ok, why = False, f"raised {type(e).__name__}: {e}"
            rep["checks"][name] = {"ok": ok, "reason": why}
            if ok is False:
                (fail if hard else rep["warnings"].append)(f"{name}: {why}")
    rep["ok"] = not rep["errors"]
    return rep


def main() -> None:
    """Command line: ``python -m modo_sim.bench.check --world-model package.module:Class``."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", required=True, help="wm.pt checkpoint, 'oracle', 'frozen' or package.module:Class")
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--skip-extra", action="store_true",
                   help="Leave out the batch-parity, determinism and action-response checks.")
    args = p.parse_args()
    rep = check(args.world_model, args.env_id, args.episodes, args.steps, extra=not args.skip_extra)
    print(f"world model : {rep.get('name')}  (context {rep.get('context')}, privileged {rep.get('privileged')})")
    if "readout_t_pos_err_cm" in rep:
        print(f"read-out    : T position {rep['readout_t_pos_err_cm']:.2f} cm, yaw {rep['readout_t_yaw_err_deg']:.2f} deg "
              "(context frames vs true state)")
    if "step_ms" in rep:
        print(f"speed       : {rep['step_ms']:.2f} ms per step; about {rep['estimated_track_minutes_wm_only']:.0f} min "
              "of world-model time for a 10-policy, 30-seed track (physics time not included)")
    for name, c in rep.get("checks", {}).items():
        status = "SKIP" if c["ok"] is None else ("PASS" if c["ok"] else "FAIL")
        print(f"{name.replace('_', ' '):12s}: {status} - {c['reason']}")
    for w in rep["warnings"]:
        print("WARNING     :", w)
    for e in rep["errors"]:
        print("ERROR       :", e)
    print("PASS" if rep["ok"] else "FAIL")
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
