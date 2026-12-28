# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Importance sampling and doubly robust off-policy evaluation of the mixed Push-T pool (issue #468).

Uses the logged data, start states and policy actions of ``benchmarks/fqe_baseline.py`` (``prepare``) and the
estimators of ``modo_sim.bench.ope``:

* per-decision importance sampling (PDIS) and weighted per-decision importance sampling (WPDIS) on the logged
  episodes, with exact per-step ratios for the policies whose action distribution is known in closed form
  (``random``, the scripted expert with noise ``eps``, ``hold``);
* per-decision doubly robust (DR) with the FQE fit of each FQE seed as the value model and FQE's value at the
  benchmark's start states as the start value.

Which policies qualify for importance sampling, and why, is in ``docs/benchmark/baselines.md``. In short: the
Diffusion Policy checkpoints sample their actions through a diffusion process whose density has no closed form,
so they get no importance weight (their PDIS is 0, WPDIS undefined and written as 0, DR equals FQE). ``hold``
and the noise-free expert are deterministic, so only logged expert actions equal to theirs carry weight.

Writes the report (``--out``) and one ``baseline_scores`` file per estimator (``--scores-prefix`` + ``_pdis``,
``_wpdis``, ``_dr``), which become rows of ``benchmarks/baselines_table.py`` once committed. Work is kept in
``<out>.partial.sqlite3`` (``--resume``, ``--max-minutes``).

    python benchmarks/ope_baselines.py --out ope_baselines_mixed_g095.json \\
        --scores-prefix research/results/push_t/ope_mixed_g095_5seeds
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import fqe_baseline as fb  # noqa: E402
from modo_sim.bench import ope  # noqa: E402
from modo_sim.bench.checkpoint import Checkpoint, StoppedEarly, add_resume_options  # noqa: E402
from modo_sim.bench.fidelity import _git_commit, to_delta  # noqa: E402

ESTIMATORS = {"pdis": "per-decision importance sampling", "wpdis": "weighted per-decision importance sampling",
              "dr": "doubly robust (FQE value model)"}


def target_of(name: str) -> dict:
    """How a pool policy's action distribution enters the importance ratios (see modo_sim.bench.ope)."""
    if name == "random":
        return {"kind": "random", "qualifies": True}
    if name.startswith("expert_eps"):
        return {"kind": "expert", "eps": float(name[len("expert_eps"):]), "qualifies": True}
    if name == "hold":
        return {"kind": "deterministic", "qualifies": True}
    if name.startswith("dp_"):
        return {"kind": "deterministic", "qualifies": False,
                "why": "diffusion sampling: no closed-form action density, so no importance weight"}
    raise ValueError(f"unknown pool policy {name!r}")


def actions_at_logged_states(det_next: np.ndarray, det_first: np.ndarray, lengths: list[int]) -> list[np.ndarray]:
    """A policy's action at every logged state s_t of each episode, from its actions at the next states
    (``det_next``, one per transition, in episode order) and at each episode's first state (``det_first``)."""
    out, i = [], 0
    for e, n in enumerate(lengths):
        out.append(np.concatenate([det_first[e:e + 1], det_next[i:i + n - 1]]))
        i += n
    return out


def ratios(ctx: dict, a, name: str, det_first: dict) -> np.ndarray:
    """Group-weighted per-step ratios (episodes, steps) of one pool policy on the logged episodes."""
    eps_list, n_r = ctx["episodes"], a.random_episodes
    lengths = [len(ep["deltas"]) for ep in eps_list]
    tgt = target_of(name)
    if not tgt["qualifies"]:
        return np.zeros((len(eps_list), lengths[0]))
    det = None
    if tgt["kind"] != "random":
        det = actions_at_logged_states(ctx["acts"][name][0]["det"], det_first[name], lengths)
    rows = []
    for e, ep in enumerate(eps_list):
        behaviour = "random" if e < n_r else "deterministic"
        clipped = ope.random_clipped(ep["states"][:-1], ep["deltas"]) if behaviour == "random" else None
        t = {"kind": tgt["kind"], "eps": tgt.get("eps", 0.0), "det": None if det is None else det[e]}
        w = ope.step_ratios(t, behaviour, ep["deltas"], clipped, tol=a.match_tol)
        frac = (n_r if behaviour == "random" else len(eps_list) - n_r) / len(eps_list)
        rows.append(ope.group_weights(w[None], frac)[0])
    return np.stack(rows)


def run(a, deadline=None) -> dict:
    ctx = fb.prepare(a, deadline, kind="ope")
    eps_list, s0, cp, log = ctx["episodes"], ctx["s0"], ctx["checkpoint"], ctx["log"]
    if len({len(ep["deltas"]) for ep in eps_list}) != 1:
        raise ValueError("the estimators need logged episodes of one length")
    firsts = np.stack([ep["states"][0] for ep in eps_list])

    # actions at each logged episode's first state, for the deterministic and expert targets
    exp_first, _ = ctx["cached"]("expert_logstart", lambda: (fb.expert_actions(firsts, cp, "logstart"), firsts[:0, :2]))
    hold_first = np.array([to_delta(np.clip(x[:2] / 0.315, -1, 1), x[:2], ctx["backend"]) for x in firsts])
    det_first = {n: exp_first for n in fb.POOL if n.startswith("expert_eps")} | {"hold": hold_first}

    R = np.stack([ep["coverage"][1:] for ep in eps_list]).astype(np.float64)
    S = torch.as_tensor(ctx["s"])
    A = torch.as_tensor(np.concatenate([ep["deltas"] for ep in eps_list]))

    def t(x):
        return None if x is None else torch.as_tensor(np.asarray(x, np.float32))

    data = {"s": S, "a": A, "s2": t(ctx["s2"]), "r": t(R.ravel()), "mean": ctx["s"].mean(0),
            "std": ctx["s"].std(0) + 1e-6}
    report_policies: list[dict] = []
    est: dict[str, dict[str, list[float]]] = {k: {} for k in ESTIMATORS}
    for name in fb.POOL:
        tgt = target_of(name)
        W = ratios(ctx, a, name, det_first)
        pd, wp = ope.pdis(R, W, a.gamma), ope.wpdis(R, W, a.gamma)
        nxt, st = ctx["acts"][name]
        nxt = {k: (t(v) if k != "eps" else v) for k, v in nxt.items()}
        st = {k: (t(v) if k != "eps" else v) for k, v in st.items()}
        drs, fqes = [], []
        for seed in range(a.fqe_seeds):
            key = f"dr:{name}:{seed}"
            got = cp.get_json(key)
            if got is None:
                value, q = fb.fqe(data, nxt, (t(s0), st), a.gamma, a.iters, a.steps, a.batch, seed, return_q=True)
                with torch.no_grad():
                    Q = q(S, A).numpy().reshape(R.shape)
                    Vn = fb.policy_value(q, data["s2"], nxt).clamp(0.0, 1.0).numpy().reshape(R.shape)
                got = {"fqe": value, "dr": ope.dr(R, W, Q, Vn, value, a.gamma)}
                cp.put_json(key, got)
            drs.append(got["dr"])
            fqes.append(got["fqe"])
        ess = ope.effective_sample_size(W)
        steps = sorted({k for k in (0, 9, 49, R.shape[1] - 1) if k < R.shape[1]})
        est["pdis"][name], est["wpdis"][name], est["dr"][name] = [pd], [wp], drs
        report_policies.append({
            "policy": name, "qualifies": tgt["qualifies"], **({"why_not": tgt["why"]} if "why" in tgt else {}),
            "pdis": pd, "wpdis": wp, "dr": drs, "fqe": fqes,
            "supported_episodes_at_step": {str(k): int(np.sum(np.cumprod(W, 1)[:, k] > 0))
                                           for k in steps},
            "effective_sample_size_at_step": {str(k): float(ess[k]) for k in steps}})
        log(f"{name:26s} PDIS {pd:.3f}  WPDIS {wp:.3f}  DR {np.mean(drs):.3f}  FQE {np.mean(fqes):.3f}")
    setting = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()
               if k not in ("resume", "max_minutes")}
    report = {"setting": setting, "estimators": ESTIMATORS,
              "logged_data": {"random_episodes": a.random_episodes, "expert_episodes": a.expert_episodes,
                              "horizon": a.horizon, "seeds": "random 1000.., expert 0.. (training seeds)"},
              "start_states": {"first_seed": a.first_seed, "n": a.seeds},
              "policies": report_policies, "git_commit": _git_commit(),
              "minutes": round((time.time() - ctx["t0"]) / 60, 1)}
    cp.finish(a.out, report, newline=True)
    if a.scores_prefix is not None:
        for key, desc in ESTIMATORS.items():
            reps = [{n: float(est[key][n][k]) for n in fb.POOL} for k in range(len(est[key][fb.POOL[0]]))]
            doc = {"kind": "baseline_scores", "signal": f"{desc.split(' (')[0]}, gamma {a.gamma:g}",
                   "description": f"{desc}; logged data {a.random_episodes} random + {a.expert_episodes} expert "
                                  "episodes on training seeds; Diffusion Policy checkpoints get no importance "
                                  "weight; benchmarks/ope_baselines.py",
                   "higher_is_better": True, "replicates": reps, "report": str(a.out), "setting": setting}
            path = Path(f"{a.scores_prefix}_{key}.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(doc, indent=1) + "\n")
            log(f"-> {path}")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--random-episodes", type=int, default=20)
    p.add_argument("--expert-episodes", type=int, default=20)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--first-seed", type=int, default=200_000, help="first benchmark start state (FQE start values)")
    p.add_argument("--seeds", type=int, default=30, help="benchmark start states")
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--iters", type=int, default=100, help="FQE target-network updates")
    p.add_argument("--steps", type=int, default=200, help="FQE gradient steps per target update")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--noise-samples", type=int, default=8)
    p.add_argument("--fqe-seeds", type=int, default=5, help="FQE fits (value models for DR) per policy")
    p.add_argument("--match-tol", type=float, default=1e-5,
                   help="a deterministic target matches a logged expert action within this (delta units)")
    p.add_argument("--cache", type=Path, default=Path(".fqe_cache"))
    p.add_argument("--out", type=Path, default=Path("ope_baselines.json"))
    p.add_argument("--scores-prefix", type=Path, default=None,
                   help="also write <prefix>_pdis.json, _wpdis.json and _dr.json as baseline_scores files")
    add_resume_options(p)
    a = p.parse_args(argv)
    if a.random_episodes < 1 or a.expert_episodes < 0:
        p.error("need at least one random episode")
    deadline = time.monotonic() + 60 * a.max_minutes if a.max_minutes is not None else None
    try:
        run(a, deadline)
    except StoppedEarly:
        Checkpoint(str(a.out) + ".partial.sqlite3").stop(a.max_minutes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
