# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""``modo-eval real``: score a world model against logged real outcomes with one command (issue #399).

    modo-eval real --world-model kit --source path/to/real_episodes --out real_result.json
    modo-eval verify real_result.json

For every real episode of the source the world model is rolled **open loop** from the episode's real start with
the episode's logged actions, and its final pose is mapped to the task outcome (Push-T coverage of the goal),
then compared with the real outcome:

1. The real start (``start_state``: ``t_pose`` = block x, y, yaw and ``pusher_xy``) is placed in Modo's Push-T
   scene, the digital twin of the table.
2. The first ``context - 1`` logged actions are executed there, which gives the context frames (and, for the
   privileged physics references only, the true states), as in the benchmark protocol.
3. The model imagines the remaining logged actions; its last pose gives the imagined coverage.
4. The real outcome is the episode's ``score`` (its logged coverage) or, when the source gives only the final
   pose, the coverage of that pose.

The output is a real-ground-truth result file (``modo_sim.bench.real_results``): it keeps the Fidelity layout,
so ``modo-eval verify`` and the analysis scripts read it, with ``summary.per_episode`` holding one row per
episode (real outcome, imagined outcome, whether the two verdicts agree). Ranking metrics need several policies
that share their start poses; every policy must cover the same start poses.

Sources (``--source``):

* a folder of real-episode records (``modo_sim.real.records.write_episodes``; ``index.json`` plus
  ``episodes/*.npz``): the common format of every real loader in Modo. Poses must be in Modo's table frame
  (metres, block yaw in radians, target at the scene's goal) and actions either Modo's delta actions
  (``--action-units modo``, 1.0 = 2 cm per 20 ms step) or pusher displacements in metres per logged step
  (``--action-units metres``), each split into ``--steps-per-action`` Modo steps.

A source in another frame (the Columbia robot frame, TriFinger) is converted by its loader first; this command
does not guess frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

MODO_ACTION_M = 0.02   # metres per unit of a Modo delta action
SOURCES = (
    ("records folder", "a folder written by modo_sim.real.records.write_episodes (index.json + episodes/*.npz)"),
)


def modo_actions(actions: np.ndarray, units: str, steps_per_action: int) -> np.ndarray:
    """Logged actions as Modo delta actions in [-1, 1], one per 20 ms step."""
    a = np.asarray(actions, np.float64).reshape(-1, 2) if np.size(actions) else np.zeros((0, 2))
    if units == "metres":
        a = a / (MODO_ACTION_M * steps_per_action)
    elif units != "modo":
        raise ValueError(f"action units must be 'modo' or 'metres', got {units!r}")
    a = np.repeat(a, steps_per_action, axis=0)
    if np.any(np.abs(a) > 1 + 1e-6):
        raise ValueError(f"actions exceed Modo's range [-1, 1] (largest {np.abs(a).max():.2f}); check "
                         "--action-units and --steps-per-action")
    return np.clip(a, -1, 1).astype(np.float32)


def _start(ep) -> tuple[float, float, float, float, float]:
    try:
        tx, ty, tyaw = (float(v) for v in ep.start_state["t_pose"][:3])
        px, py = (float(v) for v in ep.start_state["pusher_xy"][:2])
    except (KeyError, ValueError, TypeError) as e:
        raise ValueError(f"{ep.episode_id}: start_state needs t_pose (x, y, yaw) and pusher_xy (x, y)") from e
    return tx, ty, tyaw, px, py


def rollout(wm, ep, env, units: str = "modo", steps_per_action: int = 1) -> dict[str, Any]:
    """Imagined and real outcome of one episode (see the module docstring)."""
    actions = modo_actions(ep.actions, units, steps_per_action)
    K = int(wm.context)
    if len(actions) < K:
        raise ValueError(f"{ep.episode_id}: {len(actions)} actions, fewer than the model's context {K}")
    env.reset(seed=0)
    backend = env.unwrapped.backend
    backend.set_start_pose(*_start(ep))
    obs = env.unwrapped._get_obs()
    frames, states = [obs["rgb"]], [obs["state"]]
    for a in actions[:K - 1]:
        obs, *_ = env.step(a)
        frames.append(obs["rgb"])
        states.append(obs["state"])
    pose = np.asarray(wm.reset(np.stack(frames), actions[:K - 1], np.stack(states) if wm.privileged else None))[-1]
    for a in actions[K - 1:]:
        pose = np.asarray(wm.step(a))
    if not np.all(np.isfinite(pose)):
        imagined = 0.0
    else:
        imagined = backend.coverage_from_pose(pose[2:4], float(np.arctan2(pose[5], pose[4])))[0]
    if ep.score is not None:
        real, how = float(ep.score), "logged score"
    elif ep.final_pose is not None:
        fp = ep.final_pose
        real, how = backend.coverage_from_pose(np.array(fp[:2]), float(fp[2]))[0], "coverage of the logged final pose"
    else:
        raise ValueError(f"{ep.episode_id}: no real outcome (score or final_pose)")
    return {"episode_id": ep.episode_id, "policy": ep.policy_id, "start_pose_id": ep.start_state_id,
            "real": float(real), "imagined": float(imagined), "real_outcome_from": how, "steps": len(actions)}


def evaluate(world_model: str, episodes: Sequence, units: str = "modo", steps_per_action: int = 1,
             success_coverage: float | None = None, source: str = "") -> dict:
    """A real-ground-truth result document for ``world_model`` on ``episodes``."""
    import gymnasium as gym

    import modo_sim  # noqa: F401  (registers the tasks)
    from modo_sim.bench import real_results as rr
    from modo_sim.bench.metrics import SUCCESS_COVERAGE
    from modo_sim.bench.world_model_api import load_world_model

    thr = SUCCESS_COVERAGE if success_coverage is None else float(success_coverage)
    eps = list(episodes)
    if not eps:
        raise ValueError("the source has no episodes")
    for e in eps:
        if e.policy_id is None or e.start_state_id is None:
            raise ValueError(f"{e.episode_id}: needs policy_id and start_state_id to be grouped into a ranking")
    wm = load_world_model(world_model)
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state")
    try:
        rows = [rollout(wm, e, env, units, steps_per_action) for e in eps]
    finally:
        env.close()
    for r in rows:
        r["agree"] = (r["real"] >= thr) == (r["imagined"] >= thr)
    ids = list(dict.fromkeys(str(r["start_pose_id"]) for r in rows))
    by: dict[str, dict[str, dict]] = {}
    meta = {e.episode_id: e for e in eps}
    for r in rows:
        slot = by.setdefault(str(r["policy"]), {})
        if str(r["start_pose_id"]) in slot:
            raise ValueError(f"policy {r['policy']} has two episodes from start pose {r['start_pose_id']}")
        slot[str(r["start_pose_id"])] = r
    outcomes: dict[str, tuple[list[float], list[float]]] = {}
    prov: dict[str, list[dict]] = {}
    for pol, slot in by.items():
        missing = [i for i in ids if i not in slot]
        if missing:
            raise ValueError(f"policy {pol} has no episode from start poses {missing}; every policy must cover "
                             "the same start poses")
        outcomes[pol] = ([slot[i]["real"] for i in ids], [slot[i]["imagined"] for i in ids])
        prov[pol] = []
        for i in ids:
            e = meta[slot[i]["episode_id"]]
            prov[pol].append({"start_pose_id": i, **e.metadata,
                              "video": str(e.metadata.get("video") or f"{e.source}:{e.episode_id}"),
                              "tracker": str(e.metadata.get("tracker") or slot[i]["real_outcome_from"]),
                              "episode_id": e.episode_id})
    return rr.build(outcomes, prov, ids, world_model=world_model, dataset=source or eps[0].source,
                    robot=eps[0].robot, rollout="open loop with the logged actions from the real start",
                    action_units=units, steps_per_action=steps_per_action, success_coverage=thr,
                    per_episode=rows,
                    episode_agreement=float(np.mean([r["agree"] for r in rows])))


def table(result: dict) -> str:
    rows = result["summary"]["per_episode"]
    lines = [f"{'episode':32s} {'policy':16s} {'real':>6s} {'imagined':>9s}  agree"]
    lines += [f"{r['episode_id'][:32]:32s} {str(r['policy'])[:16]:16s} {r['real']:6.3f} {r['imagined']:9.3f}  "
              f"{'yes' if r['agree'] else 'NO'}" for r in rows]
    s = result["summary"]
    lines.append(f"episodes {len(rows)}, verdicts agree on {s['episode_agreement']:.0%}; policies "
                 f"{s['n_policies']}, Spearman {s['spearman']:.3f}, mean |gap| {s['mean_abs_gap']:.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from modo_sim.real.records import read_episodes

    epilog = "Sources:\n" + "\n".join(f"  {k}: {v}" for k, v in SOURCES) + \
        "\n\nPoses in Modo's table frame; see the module docstring of modo_sim.bench.real_eval."
    p = argparse.ArgumentParser(prog="modo-eval real", description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=epilog)
    p.add_argument("--world-model", required=True, help="any form modo-eval accepts (see 'modo-eval list')")
    p.add_argument("--source", required=True, type=Path, help="real episodes (see Sources below)")
    p.add_argument("--out", type=Path, default=None, help="write the result JSON here")
    p.add_argument("--action-units", choices=["modo", "metres"], default="modo")
    p.add_argument("--steps-per-action", type=int, default=1, help="Modo 20 ms steps per logged action")
    p.add_argument("--success-coverage", type=float, default=None, help="verdict threshold (default: the task's)")
    p.add_argument("--no-verify-sha", action="store_true", help="do not check the records' SHA-256")
    a = p.parse_args(argv)
    if not (a.source / "index.json").is_file():
        p.error(f"{a.source} is not a records folder (no index.json)")
    eps = read_episodes(a.source, verify=not a.no_verify_sha)
    try:
        result = evaluate(a.world_model, eps, a.action_units, a.steps_per_action, a.success_coverage,
                          source=str(a.source))
    except ValueError as e:
        print(f"modo-eval real: {e}", file=sys.stderr)
        return 2
    print(table(result))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
