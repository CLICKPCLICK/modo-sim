# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Direct success predictor as a no-rollout baseline (issue #493).

1. Run every policy of the pool in MuJoCo from training seeds (default 120000 on; never the benchmark's dev,
   out-of-distribution or test start states) and record its start state, coverage at reset and physics success
   (final coverage at least the success threshold). Only the first frame is rendered.
2. Fit ``modo_sim.bench.direct_predictor.SuccessClassifier`` on those outcomes.
3. Read the start states of the evaluation start states (by default the 80 locked test start states of the
   headline results, seed 900000 on) with ``env.reset`` only, and predict each policy's success probability there.
   No outcome of an evaluation start state is read.

Two ``baseline_scores`` files are written, each a row of ``benchmarks/baselines_table.py`` once committed:
``--out`` (one model fitted on every policy) and ``--out-lopo`` (leave-one-policy-out: each policy predicted by a
model fitted without it). A policy's score is its mean predicted success probability; ``per_start_state`` keeps
the probabilities, so the table also scores episode verdicts (pass when the probability is at least 0.5).

Physics episodes are kept in ``<out>.partial.sqlite3``; ``--max-minutes`` stops after completed episodes and
exits 3, ``--resume`` continues.

    python benchmarks/direct_success_predictor.py \\
        --out research/results/push_t/direct_success_predictor_mixed_100seeds.json \\
        --out-lopo research/results/push_t/direct_success_predictor_lopo_mixed_100seeds.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from wm_action_error import POOL, policy_spec  # noqa: E402

from modo_sim.bench import direct_predictor as dp  # noqa: E402
from modo_sim.bench.checkpoint import (  # noqa: E402
    Checkpoint, StoppedEarly, add_resume_options, code_identity, file_identity,
)
from modo_sim.bench.fidelity import _git_commit  # noqa: E402
from modo_sim.bench.metrics import success_coverage  # noqa: E402

ENV_ID = "ModoPushT-v0"
FIRST_SEED = 120_000
EVAL_FIRST_SEED, EVAL_SEEDS = 900_000, 80      # the start states of the headline result files (runs 88b-88d)
PASS_PROBABILITY = 0.5


def reset_states(seeds, env_id: str = ENV_ID) -> tuple[np.ndarray, np.ndarray]:
    """Start states (N, 11) and coverage at reset (N,) of ``seeds``; no step is taken."""
    import gymnasium as gym

    import modo_sim  # noqa: F401  (registers the environments)

    env = gym.make(env_id, obs_mode="state").unwrapped
    S, C = [], []
    for s in seeds:
        obs, info = env.reset(seed=int(s))
        S.append(np.asarray(obs["state"] if isinstance(obs, dict) else obs, np.float64))
        C.append(float(info["coverage"]))
    env.close()
    return np.stack(S), np.array(C)


def collect(policies, specs, seeds, horizon: int, cp: Checkpoint, log=print) -> dict:
    """Physics records per policy: seeds, start state, coverage at reset, final coverage and success."""
    from modo_sim.bench.policies import make_policy
    from modo_sim.bench.protocol import run_ground_truth

    thr = success_coverage(ENV_ID)
    records = {}
    for name in policies:
        pol = None
        S0, C0, CF = [], [], []
        for seed in seeds:
            key = f"episode:{name}:{seed}"
            got = cp.get_arrays(key)
            if got is None:
                pol = pol or make_policy(specs[name])
                states, _, _, _, covs = run_ground_truth(pol, seed, horizon, 2, matched=True, env_id=ENV_ID,
                                                         n_frames=1)
                got = (states[0], np.array([covs[0], covs[-1]]))
                cp.put_arrays(key, *got)
            S0.append(got[0])
            C0.append(float(got[1][0]))
            CF.append(float(got[1][1]))
        cf = np.array(CF)
        records[name] = {"seeds": list(seeds), "start_state": np.stack(S0), "start_coverage": np.array(C0),
                         "final_coverage": cf, "passed": cf >= thr}
        log(f"{name}: physics success {np.mean(cf >= thr):.2f} on {len(cf)} training seeds")
    return records


def scores_file(signal: str, description: str, probs: dict, policies, eval_seeds, setting: dict,
                training: dict, extra: dict) -> dict:
    return {"kind": "baseline_scores", "signal": signal, "description": description, "higher_is_better": True,
            "replicates": [{p: float(np.mean(probs[p])) for p in policies}],
            "per_start_state": {p: [float(v) for v in probs[p]] for p in policies},
            "pass_threshold": PASS_PROBABILITY,
            "start_states": {"env_id": ENV_ID, "first_seed": int(eval_seeds[0]), "n": len(eval_seeds)},
            "training": training, "setting": setting, **extra}


def run(a, deadline=None) -> tuple[dict, dict]:
    if a.episodes < 1:
        raise ValueError("--episodes must be >= 1")
    seeds = list(range(a.first_seed, a.first_seed + a.episodes))
    dp.check_training_seeds(seeds)
    eval_seeds = list(range(a.eval_first_seed, a.eval_first_seed + a.eval_seeds))
    if set(seeds) & set(eval_seeds):
        raise ValueError("training and evaluation start states overlap")
    t0 = time.time()
    specs = {name: policy_spec(name, a.dp_dir) for name in a.policies}
    weights = {name: file_identity(s[1]) for name, s in specs.items() if s[0] == "dp"}
    settings = {"kind": "direct_success_predictor", "env_id": ENV_ID, "policies": a.policies,
                "first_seed": a.first_seed, "episodes": a.episodes, "horizon": a.horizon, "weights": weights,
                "code": code_identity()}
    cp = Checkpoint.start(a.out, settings, a.resume, deadline)

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)

    records = collect(a.policies, specs, seeds, a.horizon, cp, log)
    S_eval, C_eval = reset_states(eval_seeds)
    X_eval = dp.start_features(S_eval, C_eval)
    in_pool = dp.in_pool_predict(records, X_eval, a.policies, a.l2)
    lopo = dp.lopo_predict(records, X_eval, a.policies, a.l2)
    training = {"first_seed": a.first_seed, "episodes_per_policy": a.episodes, "horizon": a.horizon,
                "success_coverage": success_coverage(ENV_ID),
                "physics_success_rate": {p: float(np.mean(r["passed"])) for p, r in records.items()}}
    setting = {k: v for k, v in settings.items() if k != "code"} | {"l2": a.l2}
    extra = {"command": " ".join(sys.argv), "git_commit": _git_commit(), "minutes": round((time.time() - t0) / 60, 1)}
    base = (f"logistic regression on start state x policy descriptor, fitted on physics outcomes of {a.episodes} "
            f"training seeds per policy from {a.first_seed}; mean predicted success probability; "
            "benchmarks/direct_success_predictor.py")
    res = scores_file("direct success predictor", base, in_pool, a.policies, eval_seeds, setting, training, extra)
    res_lopo = scores_file("direct success predictor, policy left out",
                           base + "; each policy predicted by a model fitted without it", lopo, a.policies,
                           eval_seeds, setting, training, extra)
    return res, res_lopo


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--policies", nargs="+", default=POOL)
    p.add_argument("--dp-dir", type=Path, default=None, help="folder with dp_pusht_state_step<N>.pt files")
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--episodes", type=int, default=100, help="training seeds per policy")
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--eval-first-seed", type=int, default=EVAL_FIRST_SEED)
    p.add_argument("--eval-seeds", type=int, default=EVAL_SEEDS)
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--out-lopo", type=Path, required=True)
    add_resume_options(p)
    a = p.parse_args(argv)
    deadline = None if a.max_minutes is None else time.monotonic() + a.max_minutes * 60
    try:
        res, res_lopo = run(a, deadline)
    except StoppedEarly:
        Checkpoint(str(a.out) + ".partial.sqlite3").stop(a.max_minutes)
    a.out_lopo.parent.mkdir(parents=True, exist_ok=True)
    a.out_lopo.write_text(json.dumps(res_lopo, indent=1) + "\n")
    Checkpoint(str(a.out) + ".partial.sqlite3").finish(a.out, res, newline=True)
    for r in (res, res_lopo):
        print(r["signal"], json.dumps(r["replicates"][0], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
