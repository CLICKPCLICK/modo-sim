# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Offline ranking baselines for the TriFinger checkpoint pool on real data (issue #462). [EXPERIMENTAL]

On real data a world model has to beat cheap offline signals. This ranks the released TriFinger push checkpoints
(``modo_sim.real.trifinger_policy``) from logged real episodes alone, with no simulator and no world model:

- **FQE** (fitted Q evaluation), the same procedure and code as Modo's Push-T baseline
  (``benchmarks/fqe_baseline.py``): Q(o, a) is fitted to ``(1 - gamma) * r + gamma * Q(o', pi(o'))`` on the logged
  real transitions (97-D observation, 9 joint torques), with the logged rewards rescaled to [0, 1] by their range in
  the data; a checkpoint's score is Q at the first observation of every logged episode with its own action.
- **Logged return of matched episodes**: for each checkpoint, the logged episodes whose torques are closest to what
  the checkpoint would have done at the same observations (mean squared difference over the episode); its score is
  the mean per-step reward of the closest ``--match-fraction`` of episodes (10% by default, at least one).

Each ranking is compared with reference scores of the same checkpoints (``--reference``, a JSON object
``{checkpoint name: score}``, for example their real success rates) with Spearman, Kendall tau-b, pairwise
agreement and MMRV (``modo_sim.bench.metrics``). ``--world-model`` adds a world model's scores of the checkpoints
in the same format, so all rankings sit in one table against the same references.

    python benchmarks/trifinger_ope.py --records records/trifinger_push_real_expert \\
        --checkpoints checkpoints/push --reference reference_rates.json --out trifinger_ope.json

The work of every checkpoint is kept in ``<out>.partial.json`` and reused when the command runs again with the
same settings and files (an interrupted run resumes); ``--max-minutes`` stops between checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import fqe_baseline as fb  # noqa: E402
from modo_sim.bench.metrics import kendall_tau_b, mmrv, pairwise_agreement, spearman  # noqa: E402
from modo_sim.bench.resume import write_json  # noqa: E402

TRACK = "trifinger-offline-ranking"
DEFAULTS = {"gamma": 0.99, "iters": 20, "steps": 200, "batch": 512, "seed": 0, "match_fraction": 0.1}


def _obs(ep) -> np.ndarray:
    return np.asarray(ep.observations["obs"], np.float32)


def fqe_data(episodes: list) -> dict[str, Any]:
    """Logged transitions as FQE inputs: observations, torques, rescaled rewards, next observations, start states."""
    import torch

    S, A, R, S2, S0 = [], [], [], [], []
    for ep in episodes:
        o, a = _obs(ep), np.asarray(ep.actions, np.float32)
        if "reward" not in ep.observations:
            raise ValueError(f"{ep.episode_id}: no rewards in the record; FQE needs them")
        r = np.asarray(ep.observations["reward"], np.float64).reshape(-1)
        n = min(len(o), len(a), len(r))
        if n < 2:
            continue
        S.append(o[:n - 1])
        A.append(a[:n - 1])
        R.append(r[:n - 1])
        S2.append(o[1:n])
        S0.append(o[0])
    if not S:
        raise ValueError("no episode has two or more steps")
    s = np.concatenate(S)
    rew = np.concatenate(R)
    lo, hi = float(rew.min()), float(rew.max())
    scaled = (rew - lo) / (hi - lo) if hi > lo else np.zeros_like(rew)
    std = s.std(0)
    std[std < 1e-6] = 1.0
    t = torch.as_tensor
    return {"s": t(s), "a": t(np.concatenate(A)), "r": t(scaled.astype(np.float32)), "s2": t(np.concatenate(S2)),
            "s0": t(np.stack(S0)), "mean": s.mean(0).astype(np.float32), "std": std.astype(np.float32),
            "reward_range": [lo, hi]}


def _actions(policy: Callable[[np.ndarray], np.ndarray], obs: np.ndarray, chunk: int = 4096) -> np.ndarray:
    return np.concatenate([np.asarray(policy(obs[i:i + chunk]), np.float32) for i in range(0, len(obs), chunk)])


def fqe_score(policy: Callable[[np.ndarray], np.ndarray], data: dict[str, Any], gamma: float, iters: int, steps: int,
              batch: int, seed: int) -> float:
    """FQE value of ``policy`` at the logged start observations (a discounted mean of the rescaled reward)."""
    import torch

    def acts(o):
        return {"det": torch.as_tensor(_actions(policy, o.numpy())), "noise": None, "eps": 0.0}

    return float(fb.fqe(data, acts(data["s2"]), (data["s0"], acts(data["s0"])), gamma, iters, steps, batch, seed))


def matched_return(policy: Callable[[np.ndarray], np.ndarray], episodes: list, fraction: float) -> dict[str, Any]:
    """Mean per-step reward (and success rate, where logged) of the episodes whose torques match ``policy`` best."""
    dist, ret, succ = [], [], []
    for ep in episodes:
        o, a = _obs(ep), np.asarray(ep.actions, np.float32)
        n = min(len(o), len(a))
        dist.append(float(np.mean((_actions(policy, o[:n]) - a[:n]) ** 2)))
        ret.append(float(np.mean(ep.observations["reward"])) if "reward" in ep.observations else np.nan)
        succ.append(np.nan if ep.success is None else float(ep.success))
    k = max(1, int(round(fraction * len(episodes))))
    idx = np.argsort(np.asarray(dist), kind="stable")[:k]
    sel_s = np.asarray(succ)[idx]
    return {"score": float(np.nanmean(np.asarray(ret)[idx])), "episodes": int(k),
            "mean_action_mse": float(np.mean(np.asarray(dist)[idx])),
            "success_rate": None if np.all(np.isnan(sel_s)) else float(np.nanmean(sel_s))}


def ranking(scores: dict[str, float], reference: dict[str, float]) -> dict[str, Any]:
    """Ranking metrics of ``scores`` against ``reference`` over the checkpoints in both."""
    names = [n for n in reference if n in scores and np.isfinite(scores[n])]
    if len(names) < 2:
        return {"checkpoints": names, "spearman": None, "kendall_tau_b": None, "pairwise_agreement": None,
                "mmrv": None}
    true = [float(reference[n]) for n in names]
    pred = [float(scores[n]) for n in names]
    return {"checkpoints": names, "spearman": spearman(true, pred), "kendall_tau_b": kendall_tau_b(true, pred),
            "pairwise_agreement": pairwise_agreement(true, pred), "mmrv": mmrv(true, pred)}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def run(episodes: list, policies: dict[str, Callable[[np.ndarray], np.ndarray]], reference: dict[str, float],
        world_model: dict[str, float] | None = None, settings: dict[str, Any] | None = None,
        partial: Path | None = None, deadline: float | None = None, identity: dict[str, Any] | None = None
        ) -> dict[str, Any]:
    """Score every policy with both baselines and rank them against ``reference``.

    With ``partial`` the per-checkpoint work is stored there and reused when ``identity`` (settings and files)
    matches; ``deadline`` (``time.time()`` value) stops between checkpoints and returns ``None`` in ``"complete"``.
    """
    cfg = {**DEFAULTS, **(settings or {})}
    ident = {"settings": cfg, **(identity or {})}
    done: dict[str, dict] = {}
    if partial is not None and partial.exists():
        old = json.loads(partial.read_text())
        if old.get("identity") == ident:
            done = old["checkpoints"]
    data = fqe_data(episodes)
    complete = True
    for name, pol in policies.items():
        if name in done:
            continue
        if deadline is not None and time.time() > deadline:
            complete = False
            break
        m = matched_return(pol, episodes, cfg["match_fraction"])
        done[name] = {"fqe": fqe_score(pol, data, cfg["gamma"], cfg["iters"], cfg["steps"], cfg["batch"],
                                       cfg["seed"]),
                      "logged_return": m["score"], "matched": m}
        if partial is not None:
            write_json(partial, {"identity": ident, "checkpoints": done})
    fqe_scores = {n: done[n]["fqe"] for n in policies if n in done}
    ret_scores = {n: done[n]["logged_return"] for n in policies if n in done}
    baselines: dict[str, Any] = {
        "fqe": {"needs": "logged transitions with rewards; the checkpoint's action at every logged observation",
                "scores": fqe_scores, "ranking": ranking(fqe_scores, reference)},
        "logged_return": {"needs": "logged episodes with rewards and torques; the checkpoint's action at every "
                                   "logged observation",
                          "scores": ret_scores, "matched": {n: done[n]["matched"] for n in ret_scores},
                          "ranking": ranking(ret_scores, reference)},
    }
    if world_model is not None:
        baselines["world_model"] = {"needs": "a world model's scores of the checkpoints",
                                    "scores": dict(world_model), "ranking": ranking(world_model, reference)}
    return {"track": TRACK, "complete": complete, "settings": cfg, "episodes": len(episodes),
            "transitions": int(len(data["s"])), "reward_range": data["reward_range"], "reference": dict(reference),
            "baselines": baselines}


def table(result: dict[str, Any]) -> str:
    """Markdown table: one row per ranking."""
    lines = ["| ranking | checkpoints | Spearman | Kendall tau-b | pairwise | MMRV |", "|---|---:|---:|---:|---:|---:|"]

    def f(x):
        return "-" if x is None else f"{x:.3f}"

    for name, b in result["baselines"].items():
        r = b["ranking"]
        lines.append(f"| {name} | {len(r['checkpoints'])} | {f(r['spearman'])} | {f(r['kendall_tau_b'])} | "
                     f"{f(r['pairwise_agreement'])} | {f(r['mmrv'])} |")
    return "\n".join(lines)


def _load_scores(path: str | None) -> dict[str, float] | None:
    if path is None:
        return None
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict) or not all(isinstance(v, (int, float)) for v in raw.values()):
        raise ValueError(f"{path}: expected a JSON object {{checkpoint name: score}}")
    return {str(k): float(v) for k, v in raw.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True, help="a record set of real TriFinger push episodes (with rewards)")
    ap.add_argument("--checkpoints", required=True, help="folder of released checkpoints (searched recursively)")
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--reference", required=True, help="JSON {checkpoint name: reference score}")
    ap.add_argument("--world-model", default=None, help="JSON {checkpoint name: world-model score}, optional")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    ap.add_argument("--iters", type=int, default=DEFAULTS["iters"])
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    ap.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--match-fraction", type=float, default=DEFAULTS["match_fraction"])
    ap.add_argument("--max-minutes", type=float, default=None)
    args = ap.parse_args(argv)

    from modo_sim.real import read_episodes, read_index
    from modo_sim.real.trifinger_policy import build_pool, pool_manifest

    episodes = read_episodes(args.records)
    pool = build_pool(args.checkpoints, args.pattern)
    if not pool:
        raise SystemExit(f"no checkpoints under {args.checkpoints}")
    policies = {c.name: c.load() for c in pool}
    settings = {k: getattr(args, k) for k in ("gamma", "iters", "steps", "batch", "seed", "match_fraction")}
    identity = {"records": read_index(args.records).get("episodes"), "pool": pool_manifest(pool, args.checkpoints),
                "reference": _sha(Path(args.reference))}
    out = Path(args.out)
    deadline = time.time() + 60 * args.max_minutes if args.max_minutes else None
    result = run(episodes, policies, _load_scores(args.reference), _load_scores(args.world_model), settings,
                 partial=out.with_name(out.name + ".partial.json"), deadline=deadline, identity=identity)
    if not result["complete"]:
        print(f"stopped after {args.max_minutes} min; run the same command again to continue", file=sys.stderr)
        return 3
    result["pool"] = identity["pool"]
    write_json(out, result, indent=2, newline=True)
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
