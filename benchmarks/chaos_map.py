# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Chaos map: which start states does physics itself not decide?

For each start state and policy, run the episode once as drawn and ``--copies`` more times with the
T block moved by at most ``--radius`` metres and turned by at most ``--yaw`` degrees (sub-millimetre:
far below any camera or world model's resolution). If the copies end in different outcomes, the start
state is chaotic: no evaluator, however good, can say in advance how that episode ends, so a world
model's verdict there cannot be judged right or wrong.

Per start state the output gives the spread of final coverage, the success rate over the copies and
whether success flips. The summary gives, per policy, the share of start states whose success flips and
the mean coverage spread; these are the noise floor for per-episode verdicts (kappa, false pass/fail).

Work is kept in <out>.partial.sqlite3. Without --resume an existing partial file
is refused. --max-minutes stops after completed work, keeps the file and exits 3.

    python benchmarks/chaos_map.py --expert-eps 0 --policies ckpt.pt --seeds 30 --out chaos.json

Any registered task with a T-like block (Push-T, Push-L, Push-U, Push-T with posts, insertion) works with
``--env-id``; success is final coverage at least the task's threshold (``modo_sim.bench.metrics.success_coverage``)
and ``--spec KIND[:ARG,...]`` adds any policy kind of ``make_policy`` (for example ``insertctl:0.5``,
``spiral:0``, ``chase:0.3``, ``random``). ``--parts N`` splits the start states into N consecutive ranges, writes
each finished range to ``<out>.part<k>.json`` (skipped when it exists) and merges them into ``--out`` with
``benchmarks/chaos_merge.py``, so a long map keeps its finished parts even if the run stops.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401  (registers the environments)
from modo_sim.bench.resume import (  # noqa: E402
    Checkpoint, StoppedEarly, add_resume_options, bounded_jobs, code_identity, command, file_identity,
)
from modo_sim.bench.fidelity import _git_commit, make_policy, to_delta  # noqa: E402
from modo_sim.bench.metrics import success_coverage  # noqa: E402
from modo_sim.bench.splits import resolve_first_seed  # noqa: E402


def run_copy(policy, seed: int, horizon: int, offset: np.ndarray, env_id: str = "ModoPushT-v0") -> float:
    """Final coverage of one episode whose T block starts moved by ``offset`` = (dx, dy, dyaw)."""
    env = gym.make(env_id, obs_mode="state", action_mode="delta").unwrapped
    env.reset(seed=seed)
    b = env.backend
    q = b._qpos_idx
    b.data.qpos[q["t_x"]] += offset[0]
    b.data.qpos[q["t_y"]] += offset[1]
    b.data.qpos[q["t_yaw"]] += offset[2]
    mujoco.mj_forward(b.model, b.data)
    obs = env._get_obs()
    policy.reset(seed)
    states = [obs["state"]]
    cov = 0.0
    for _ in range(horizon):
        a = policy(states)
        obs, _, _, _, info = env.step(to_delta(a, states[-1][:2], b))
        states.append(obs["state"])
        cov = float(info["coverage"])
    env.close()
    return cov


def offsets(seed: int, copies: int, radius: float, yaw_deg: float) -> np.ndarray:
    rng = np.random.default_rng(50_000 + seed)
    r = radius * np.sqrt(rng.random(copies))
    th = rng.uniform(0, 2 * np.pi, copies)
    yaw = np.deg2rad(rng.uniform(-yaw_deg, yaw_deg, copies))
    return np.vstack([np.zeros(3), np.stack([r * np.cos(th), r * np.sin(th), yaw], 1)])


def _planner_scene(env_id: str):
    """The scene the scripted planners plan on: the task's own (without it they plan on plain Push-T)."""
    from modo_sim.env import scene_path

    return scene_path(env_id)


def _seed_job(args) -> tuple[int, list[float]]:
    spec, seed, horizon, copies, radius, yaw_deg, env_id = args
    pol = make_policy(spec, _planner_scene(env_id))
    return seed, [run_copy(pol, seed, horizon, o, env_id) for o in offsets(seed, copies, radius, yaw_deg)]


def _checkpoint_seed_job(job, path, index, deadline=None):
    seed, covs = _seed_job(job)
    if path is not None:
        Checkpoint(path, deadline).put_json(f"{index}:{seed}", covs)
    return seed, covs


def chaos_map(specs, seeds: int, first_seed: int, horizon: int, copies: int, radius: float, yaw_deg: float,
              env_id: str = "ModoPushT-v0", workers: int = 1, checkpoint: Checkpoint | None = None) -> dict:
    out: dict = {"policies": [], "success_coverage": success_coverage(env_id)}
    threshold = out["success_coverage"]
    for index, spec in enumerate(specs):
        pol = make_policy(spec, _planner_scene(env_id))
        per_seed = []
        t0 = time.time()
        jobs = [(spec, sd, horizon, copies, radius, yaw_deg, env_id) for sd in range(first_seed, first_seed + seeds)]
        results = {}
        pending = []
        for job in jobs:
            seed = job[1]
            saved = checkpoint.get_json(f"{index}:{seed}") if checkpoint else None
            if saved is None:
                pending.append(job)
            else:
                results[seed] = saved

        if workers > 1 and pending:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(workers) as ex:
                deadline = checkpoint.deadline if checkpoint else None
                arguments = ((job, checkpoint.path if checkpoint else None, index, deadline) for job in pending)
                for seed, covs in bounded_jobs(ex, _checkpoint_seed_job, arguments, workers, deadline):
                    results[seed] = covs
        else:
            for job in pending:
                seed, covs = _checkpoint_seed_job(job, checkpoint.path if checkpoint else None, index,
                                                  checkpoint.deadline if checkpoint else None)
                results[seed] = covs
        for seed in range(first_seed, first_seed + seeds):
            covs = results[seed]
            succ = [c >= threshold for c in covs]
            per_seed.append({"seed": seed, "coverage": covs, "coverage_spread": float(np.max(covs) - np.min(covs)),
                             "success_rate": float(np.mean(succ)), "success_flips": bool(0 < sum(succ) < len(succ))})
        flips = [s["success_flips"] for s in per_seed]
        spread = [s["coverage_spread"] for s in per_seed]
        row = {"policy": pol.name, "per_seed": per_seed, "flip_rate": float(np.mean(flips)),
               "mean_coverage_spread": float(np.mean(spread)), "median_coverage_spread": float(np.median(spread)),
               "share_spread_over_0.1": float(np.mean(np.array(spread) > 0.1)), "minutes": (time.time() - t0) / 60}
        print(f"{pol.name:28s} flip rate {row['flip_rate']:.2f}  coverage spread mean {row['mean_coverage_spread']:.3f} "
              f"median {row['median_coverage_spread']:.3f}  ({row['minutes']:.1f} min)", flush=True)
        out["policies"].append(row)
    return out


def parse_spec(text: str) -> tuple:
    """``KIND`` or ``KIND:ARG,ARG`` as a ``make_policy`` spec; arguments that read as numbers become floats."""
    kind, _, rest = text.partition(":")
    args: list = []
    for x in filter(None, rest.split(",")):
        try:
            args.append(float(x))
        except ValueError:
            args.append(x)
    return (kind, *args)


def part_ranges(first: int, seeds: int, parts: int) -> list[tuple[int, int]]:
    """``parts`` consecutive ``(first_seed, seeds)`` ranges covering ``first .. first + seeds - 1``."""
    if not 1 <= parts <= seeds:
        raise ValueError(f"--parts must be between 1 and the number of start states ({seeds})")
    edges = np.linspace(0, seeds, parts + 1).round().astype(int)
    return [(first + int(a), int(b - a)) for a, b in zip(edges[:-1], edges[1:])]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--policies", nargs="*", default=[], help="Diffusion Policy checkpoints.")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[], help="Scripted expert at these noise levels.")
    p.add_argument("--cem-eps", type=float, nargs="*", default=[], help="Held-out CEM planner at these noise levels.")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--split", choices=["dev", "test"], default=None,
                   help="dev or the locked test start states (needs --log-test-use). Without it, --first-seed decides.")
    p.add_argument("--log-test-use", default=None, help="Why the locked test start states are opened (logged).")
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--copies", type=int, default=8, help="Perturbed copies per start state (plus the original).")
    p.add_argument("--radius", type=float, default=5e-4, help="Largest block shift, metres (default 0.5 mm).")
    p.add_argument("--yaw", type=float, default=0.1, help="Largest block turn, degrees.")
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--spec", action="append", default=[], metavar="KIND[:ARG,...]",
                   help="Any policy kind of make_policy, for example insertctl:0.5 or random (repeatable).")
    p.add_argument("--parts", type=int, default=1, help="Split the start states into this many part files.")
    p.add_argument("--workers", type=int, default=1, help="Start states run in parallel processes.")
    add_resume_options(p)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    deadline = time.monotonic() + 60*a.max_minutes if a.max_minutes is not None else None
    first = resolve_first_seed(a.split, a.first_seed, a.log_test_use, label=str(a.out), n_seeds=a.seeds)
    specs = [("dp", c) for c in a.policies] + [("expert", e) for e in a.expert_eps] + [("cem", e) for e in a.cem_eps]
    specs += [parse_spec(t) for t in a.spec]
    if not specs:
        p.error("no policies: give --policies, --expert-eps, --cem-eps or --spec")
    if a.parts > 1:
        if a.split == "test":
            p.error("--parts does not combine with the locked test start states")
        sys.path.insert(0, str(ROOT / "benchmarks"))
        from chaos_merge import merge  # type: ignore[import-not-found]

        from modo_sim.bench.resume import write_json

        out = Path(a.out)
        files = []
        for k, (f, n) in enumerate(part_ranges(first, a.seeds, a.parts)):
            part = out.with_name(f"{out.name}.part{k}.json")
            files.append(part)
            if part.exists():
                continue
            main(_part_argv(list(argv if argv is not None else sys.argv[1:]), f, n, part))
        merged = merge(files)
        merged["command"] = command()
        write_json(out, merged, newline=True)
        print(f"-> {out} ({a.parts} parts)")
        return
    from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

    settings = {"kind": "chaos_map", **{k: v for k, v in vars(a).items() if k not in ("resume", "out", "workers", "max_minutes")},
                "first_seed": first, "policies": [file_identity(c) for c in a.policies],
                "scene": file_identity(_planner_scene(a.env_id) or DEFAULT_SCENE_PATH),
                "mujoco": mujoco.__version__, "modo": modo_sim.__version__, "numpy": np.__version__,
                "commit": _git_commit(), "code": code_identity()}
    checkpoint = Checkpoint.start(a.out, settings, a.resume, deadline)
    try:
        res = chaos_map(specs, a.seeds, first, a.horizon, a.copies, a.radius, a.yaw, a.env_id, a.workers,
                        checkpoint=checkpoint)
    except StoppedEarly:
        checkpoint.stop(a.max_minutes)
    res.update({"seeds": a.seeds, "first_seed": first, "specs": [list(s) for s in specs], "split": a.split, "horizon": a.horizon, "copies": a.copies,
                "radius_m": a.radius, "yaw_deg": a.yaw, "workers": a.workers,
                "planner_scene": str(_planner_scene(a.env_id)), "env_id": a.env_id, "mujoco_version": mujoco.__version__,
                "command": command()})
    checkpoint.finish(a.out, res)


def _part_argv(argv: list[str], first: int, seeds: int, out: Path) -> list[str]:
    """``argv`` for one part: the same options with its own start states and output, and no --parts or --split."""
    drop = {"--parts": 1, "--first-seed": 1, "--seeds": 1, "--out": 1, "--split": 1, "--log-test-use": 1}
    keep, i = [], 0
    while i < len(argv):
        name = argv[i].split("=", 1)[0]
        if name in drop:
            i += 1 if "=" in argv[i] else 1 + drop[name]
            continue
        keep.append(argv[i])
        i += 1
    return [*keep, "--first-seed", str(first), "--seeds", str(seeds), "--out", str(out)]


if __name__ == "__main__":
    main()
