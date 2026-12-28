# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World-model action error as a rollout-free ranking baseline (issue #430).

For each policy of a pool, run it in MuJoCo from training seeds (never the benchmark's dev or test start
states), then ask each world model to predict the next pose from a short window of the real episode and the
action the policy really executed (``modo_sim.bench.action_error``). A policy's score is the model's mean block
error (cm) over all windows of its episodes; lower is better. One world model is one replicate, so several
training seeds of the same architecture give an interval in ``benchmarks/baselines_table.py``.

The output is a ``baseline_scores`` file: commit it under ``research/results/`` and rerun
``python benchmarks/baselines_table.py`` to add its row. Physics episodes and per-model errors are kept in
``<out>.partial.sqlite3``; ``--max-minutes`` stops after completed work and exits 3, ``--resume`` continues.

    python benchmarks/wm_action_error.py \\
        --world-model wm_big_mix20_s0.pt --world-model wm_big_mix20_s1.pt --world-model wm_big_mix20_s2.pt \\
        --out research/results/push_t/wm_action_error_k1_big_mix20_s012.json

The default pool is the mixed Push-T pool of the headline results (five kit Diffusion Policy checkpoints, the
scripted planner at noise 0, 0.25 and 0.5, ``random`` and ``hold``); the Diffusion Policy checkpoints are
downloaded from the policy kit unless ``--dp-dir`` holds them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.action_error import FIELDS, episode_errors, summarise  # noqa: E402
from modo_sim.bench.checkpoint import (  # noqa: E402
    Checkpoint, StoppedEarly, add_resume_options, code_identity, file_identity,
)
from modo_sim.bench.fidelity import _git_commit  # noqa: E402
from modo_sim.bench.policies import make_policy  # noqa: E402
from modo_sim.bench.protocol import run_ground_truth  # noqa: E402
from modo_sim.bench.splits import DEV_FIRST_SEED, TEST_LAST_SEED  # noqa: E402

DP_STEPS = (10000, 30000, 50000, 70000, 90000)
POOL = [f"dp_pusht_state_step{s}" for s in DP_STEPS] + ["expert_eps0", "expert_eps0.25", "expert_eps0.5",
                                                         "random", "hold"]
FIRST_SEED = 100_000   # below the dev range (200000-599999) and above the dataset seeds used for training


def policy_spec(name: str, dp_dir: Path | None = None) -> tuple:
    """Spec tuple for a pool name: ``dp_pusht_state_step<N>``, ``expert_eps<e>``, ``random`` or ``hold``."""
    if name in ("random", "hold"):
        return (name,)
    if name.startswith("expert_eps"):
        return ("expert", float(name[len("expert_eps"):]))
    if name.startswith("dp_pusht_state_step"):
        if dp_dir is not None:
            path = dp_dir / f"{name}.pt"
            if not path.exists():
                raise FileNotFoundError(path)
            return ("dp", str(path))
        from huggingface_hub import hf_hub_download

        from modo_sim.cli import KIT_REPO

        return ("dp", hf_hub_download(KIT_REPO, f"policies/{name}.pt"))
    raise ValueError(f"unknown policy name {name!r}")


def check_seeds(first: int, n: int) -> None:
    """Refuse seeds that overlap the benchmark's dev, out-of-distribution or test start states."""
    if first < 0 or n < 1:
        raise ValueError("--first-seed must be >= 0 and --episodes >= 1")
    if first + n - 1 >= DEV_FIRST_SEED and first <= TEST_LAST_SEED:
        raise ValueError(f"seeds {first}..{first + n - 1} overlap the benchmark start states "
                         f"({DEV_FIRST_SEED}-{TEST_LAST_SEED}); use training seeds below {DEV_FIRST_SEED}")


def run(a, deadline=None) -> dict:
    from modo_sim.bench.world_model_api import load_world_model

    check_seeds(a.first_seed, a.episodes)
    t0 = time.time()
    specs = {name: policy_spec(name, a.dp_dir) for name in a.policies}
    weights = {name: file_identity(s[1]) for name, s in specs.items() if s[0] == "dp"}
    models = [{"spec": w, "file": file_identity(w) if Path(w).is_file() else None} for w in a.world_model]
    settings = {"kind": "wm_action_error", "policies": a.policies, "first_seed": a.first_seed,
                "episodes": a.episodes, "horizon": a.horizon, "k": a.k, "stride": a.stride,
                "models": models, "weights": weights, "code": code_identity()}
    cp = Checkpoint.start(a.out, settings, a.resume, deadline)

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)

    seeds = range(a.first_seed, a.first_seed + a.episodes)
    wms = [load_world_model(m["spec"]) for m in models]
    context = max(int(wm.context) for wm in wms)
    per_model: list[dict] = [dict() for _ in wms]
    for name, spec in specs.items():
        pol = None
        per_ep: list[list[dict]] = [[] for _ in wms]
        for seed in seeds:
            key = f"episode:{name}:{seed}"
            ep = cp.get_arrays(key)
            if ep is None:
                pol = pol or make_policy(spec)
                states, frames, _, deltas, _ = run_ground_truth(pol, seed, a.horizon, context, matched=True)
                cp.put_arrays(key, states, frames, deltas)
                ep = (states, frames, deltas)
            states, frames, deltas = ep
            for i, wm in enumerate(wms):
                ekey = f"errors:{i}:{name}:{seed}"
                saved = cp.get_arrays(ekey)
                if saved is None:
                    e = episode_errors(wm, frames, deltas, states, k=a.k, stride=a.stride)
                    cp.put_arrays(ekey, *(e[f] for f in FIELDS))
                    saved = tuple(e[f] for f in FIELDS)
                per_ep[i].append(dict(zip(FIELDS, saved)))
        for i in range(len(wms)):
            per_model[i][name] = summarise(per_ep[i])
        log(f"{name}: " + ", ".join(f"{p[name]['block_cm_mean']:.3f} cm" for p in per_model))

    return {"kind": "baseline_scores",
            "signal": f"world-model action error, {a.k} step{'s' if a.k > 1 else ''} (training seeds)",
            "description": f"mean block error (cm) of the model's {a.k}-step prediction from windows of each "
                           f"policy's own physics episodes ({a.episodes} training seeds from {a.first_seed}, "
                           f"horizon {a.horizon}); benchmarks/wm_action_error.py",
            "higher_is_better": False,
            "replicates": [{name: p[name]["block_cm_mean"] for name in a.policies} for p in per_model],
            "per_model": [{"world_model": m["spec"], "file": m["file"], "policies": p}
                          for m, p in zip(models, per_model)],
            "setting": {k: v for k, v in settings.items() if k not in ("models", "code")},
            "command": " ".join(sys.argv), "git_commit": _git_commit(), "minutes": round((time.time() - t0) / 60, 1)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--world-model", action="append", required=True,
                   help="a world model as fidelity.py takes it (checkpoint path, oracle, frozen, module:Class); "
                        "repeat for replicates")
    p.add_argument("--policies", nargs="+", default=POOL)
    p.add_argument("--dp-dir", type=Path, default=None, help="folder with dp_pusht_state_step<N>.pt files")
    p.add_argument("--first-seed", type=int, default=FIRST_SEED)
    p.add_argument("--episodes", type=int, default=10, help="physics episodes per policy")
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--k", type=int, default=1, help="prediction steps after the context window")
    p.add_argument("--stride", type=int, default=1, help="steps between window starts")
    p.add_argument("--out", type=Path, required=True)
    add_resume_options(p)
    a = p.parse_args(argv)
    deadline = None if a.max_minutes is None else time.monotonic() + a.max_minutes * 60
    try:
        res = run(a, deadline)
    except StoppedEarly:
        Checkpoint(str(a.out) + ".partial.sqlite3").stop(a.max_minutes)
    Checkpoint(str(a.out) + ".partial.sqlite3").finish(a.out, res, newline=True)
    print(json.dumps(res["replicates"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
