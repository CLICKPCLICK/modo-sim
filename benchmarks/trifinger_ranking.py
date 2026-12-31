# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""TriFinger push: rank released checkpoints in a learned model, in the simulator and against real rates (#403).

The core Modo question on real data: does a world model trained on real TriFinger transitions rank the released
push checkpoints (``modo_sim.real.trifinger_policy``) the way the simulator does, and the way the robot did?

Every checkpoint runs closed loop from the same start states and goals in

* the **simulator**: the PyBullet push environment of ``trifinger_rl_datasets``
  (``gym.make("trifinger-cube-push-sim-expert-v0", disable_env_checker=True)``, flat 97-D observations), and
* the **learned model**: ``modo_sim.real.trifinger_dynamics.TriFingerDynamics``, started from the simulator's
  first observation of the same episode and stepped with the policy's own torques on the model's observations.

An episode succeeds when it ends with the cube within 2 cm of the goal (``modo_sim.real.trifinger``). The script
writes one Fidelity-layout result file per comparison (``model_vs_sim``, and with ``--real`` also
``sim_vs_real`` and ``model_vs_real``): per-policy success rates of both sides, Spearman, Kendall tau-b and MMRV,
and 95% bootstrap intervals over start states where both sides have per-start-state outcomes. Real-robot success
rates come only from a JSON file (``{"policies": {"<checkpoint name>": {"success_rate": 0.62, "episodes": 50,
"source": "..."}}}``), never from numbers in the code.

    python benchmarks/trifinger_ranking.py --checkpoints checkpoints/push --model runs/tf_real/model.pt \\
        --start-states 30 --out-dir runs/trifinger_ranking [--real real_rates.json]

``--resume`` keeps the per-episode outcomes already in ``OUT_DIR/episodes.jsonl``, so a stopped run continues.
Needs ``trifinger_rl_datasets`` (PyBullet) for the simulator and PyTorch for the checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Protocol, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import kendall_tau_b, mmrv, spearman  # noqa: E402
from modo_sim.real.trifinger import SUCCESS_DISTANCE_M, goal_distance  # noqa: E402

TRACK = "trifinger-push-ranking"
SIM_ENV_ID = "trifinger-cube-push-sim-expert-v0"
Policy = Callable[[np.ndarray], np.ndarray]


class Evaluator(Protocol):
    """Runs one closed-loop episode of a policy from a start state; returns the final observation."""

    name: str

    def episode(self, policy: Policy, start: int, horizon: int) -> np.ndarray: ...


class SimEvaluator:
    """The PyBullet push environment of ``trifinger_rl_datasets``; start state ``k`` is ``reset(seed=k)``."""

    name = "sim"

    def __init__(self, env: Any = None) -> None:
        if env is None:
            try:
                import gymnasium as gym
                import trifinger_rl_datasets  # noqa: F401  (registers the environments)
            except ImportError as e:   # pragma: no cover - optional dependency
                raise ImportError("the simulator needs trifinger_rl_datasets (pip install trifinger_rl_datasets)") from e
            env = gym.make(SIM_ENV_ID, disable_env_checker=True)
        self.env = env

    def first_observation(self, start: int) -> np.ndarray:
        try:
            obs, _ = self.env.reset(seed=int(start))
        except AttributeError:
            # trifinger_rl_datasets 1.0.3 forwards the seed to ``sim_env.seed``, which newer trifinger_simulation
            # builds no longer have. The simulator draws goals from the global RNGs, so seed those instead
            # (as the dataset's own Evaluation does) and reset without a seed: start ``k`` stays reproducible.
            import random

            random.seed(int(start))
            np.random.seed(int(start))
            obs, _ = self.env.reset()
        return np.asarray(obs, np.float32)

    def episode(self, policy: Policy, start: int, horizon: int) -> np.ndarray:
        obs = self.first_observation(start)
        for _ in range(horizon):
            obs, _, terminated, truncated, _ = self.env.step(np.asarray(policy(obs), np.float32))
            obs = np.asarray(obs, np.float32)
            if terminated or truncated:
                break
        return obs


class ModelEvaluator:
    """A learned model (anything with ``step(obs (B, 97), action (B, 9)) -> (B, 97)``), started from the
    simulator's first observation of the same start state, so both sides see the same cube pose and goal."""

    name = "model"

    def __init__(self, model: Any, first_observation: Callable[[int], np.ndarray]) -> None:
        self.model = model
        self.first_observation = first_observation

    def episode(self, policy: Policy, start: int, horizon: int) -> np.ndarray:
        obs = np.asarray(self.first_observation(start), np.float32)
        for _ in range(horizon):
            obs = np.asarray(self.model.step(obs[None], np.asarray(policy(obs), np.float32)[None])[0], np.float32)
        return obs


def success(final_obs: np.ndarray, distance: float = SUCCESS_DISTANCE_M) -> bool:
    return bool(goal_distance(np.asarray(final_obs)[None])[0] < distance)


def run_pool(policies: dict[str, Policy], evaluators: Sequence[Evaluator], starts: Sequence[int], horizon: int,
             log: Path | None = None) -> dict[str, dict[str, list[int]]]:
    """Outcomes ``{evaluator: {policy: [0/1 per start state]}}``; with ``log``, every episode is appended to a
    JSONL file and episodes already there are not run again."""
    done: dict[tuple[str, str, int], int] = {}
    if log is not None and log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["evaluator"], r["policy"], int(r["start"]))] = int(r["success"])
    out: dict[str, dict[str, list[int]]] = {e.name: {p: [] for p in policies} for e in evaluators}
    for ev in evaluators:
        for pname, pol in policies.items():
            for s in starts:
                key = (ev.name, pname, int(s))
                if key not in done:
                    done[key] = int(success(ev.episode(pol, int(s), horizon)))
                    if log is not None:
                        log.parent.mkdir(parents=True, exist_ok=True)
                        with log.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"evaluator": ev.name, "policy": pname, "start": int(s),
                                                "success": done[key]}) + "\n")
                out[ev.name][pname].append(done[key])
    return out


def _metrics(true: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    if len(true) < 2 or np.ptp(true) == 0 or np.ptp(pred) == 0:
        return {"spearman": None, "kendall_tau_b": None, "mmrv": float(mmrv(true, pred)) if len(true) > 1 else None}
    return {"spearman": float(spearman(true, pred)), "kendall_tau_b": float(kendall_tau_b(true, pred)),
            "mmrv": float(mmrv(true, pred))}


def compare(names: list[str], truth: dict[str, Any], pred: dict[str, Any], truth_label: str, pred_label: str,
            n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """A Fidelity-layout comparison. ``truth``/``pred`` map a policy to per-start outcomes (list) or to a rate."""
    def rate(v: Any) -> float:
        return float(np.mean(v)) if isinstance(v, (list, tuple, np.ndarray)) else float(v)

    t = np.array([rate(truth[n]) for n in names])
    p = np.array([rate(pred[n]) for n in names])
    summary: dict[str, Any] = {"track": TRACK, "truth": truth_label, "prediction": pred_label, "n_policies": len(names),
                               **_metrics(t, p)}
    paired = all(isinstance(truth[n], (list, tuple)) and isinstance(pred[n], (list, tuple)) for n in names)
    if paired and n_boot > 0:
        T = np.array([truth[n] for n in names], float)
        P = np.array([pred[n] for n in names], float)
        rng = np.random.default_rng(seed)
        bs: dict[str, list[float]] = {"spearman": [], "kendall_tau_b": [], "mmrv": []}
        for _ in range(n_boot):
            idx = rng.integers(0, T.shape[1], T.shape[1])
            m = _metrics(T[:, idx].mean(1), P[:, idx].mean(1))
            for k, v in m.items():
                if v is not None:
                    bs[k].append(v)
        summary["ci95"] = {k: ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None)
                           for k, v in bs.items()}
        summary["start_states"] = int(T.shape[1])
    rows = []
    for n in names:
        row: dict[str, Any] = {"policy": n, "gt_success_rate": rate(truth[n]), "wm_success_rate": rate(pred[n])}
        if isinstance(truth[n], (list, tuple)):
            row["gt_success_per_seed"] = list(truth[n])
        if isinstance(pred[n], (list, tuple)):
            row["wm_success_per_seed"] = list(pred[n])
        rows.append(row)
    return {"summary": summary, "policies": rows}


def load_real(path: Path, names: Iterable[str]) -> dict[str, float]:
    """Real success rates per checkpoint from JSON; refuses a file that misses one of ``names``."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    pol = doc.get("policies", {})
    missing = [n for n in names if n not in pol]
    if missing:
        raise ValueError(f"{path}: no real success rate for {missing}")
    out = {}
    for n in names:
        r = float(pol[n]["success_rate"])
        if not 0.0 <= r <= 1.0:
            raise ValueError(f"{path}: success rate of {n} is {r}, not in [0, 1]")
        out[n] = r
    return out


def write_results(out_dir: Path, outcomes: dict[str, dict[str, list[int]]], real: dict[str, float] | None,
                  n_boot: int = 1000) -> dict[str, Path]:
    names = list(outcomes["sim"])
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = {"model_vs_sim": compare(names, outcomes["sim"], outcomes["model"], "sim", "model", n_boot)}
    if real is not None:
        docs["sim_vs_real"] = compare(names, real, outcomes["sim"], "real", "sim", n_boot)
        docs["model_vs_real"] = compare(names, real, outcomes["model"], "real", "model", n_boot)
    paths = {}
    for k, d in docs.items():
        paths[k] = out_dir / f"{k}.json"
        paths[k].write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs the simulator and checkpoints
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True, help="TriFinger dynamics checkpoint (model.pt)")
    p.add_argument("--start-states", type=int, default=30)
    p.add_argument("--first-start", type=int, default=0)
    p.add_argument("--horizon", type=int, default=750, help="control steps per episode")
    p.add_argument("--real", type=Path, help="JSON with real success rates per checkpoint")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    from modo_sim.real.trifinger_dynamics import TriFingerDynamics
    from modo_sim.real.trifinger_policy import TriFingerTorchPolicy, build_pool

    log = a.out_dir / "episodes.jsonl"
    if log.exists() and not a.resume:
        p.error(f"{log} exists: pass --resume to continue it")
    pool = build_pool(a.checkpoints)
    policies: dict[str, Policy] = {c.path.stem: TriFingerTorchPolicy(c.path) for c in pool}
    sim = SimEvaluator()
    model = ModelEvaluator(TriFingerDynamics.load(a.model), sim.first_observation)
    starts = list(range(a.first_start, a.first_start + a.start_states))
    outcomes = run_pool(policies, [sim, model], starts, a.horizon, log)
    real = load_real(a.real, policies) if a.real else None
    for k, path in write_results(a.out_dir, outcomes, real, a.bootstrap).items():
        s = json.loads(path.read_text())["summary"]
        print(f"{k}: Spearman {s['spearman']}, Kendall {s['kendall_tau_b']}, MMRV {s['mmrv']} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
