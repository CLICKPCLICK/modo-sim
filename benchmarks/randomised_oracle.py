# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Domain-randomised oracle (issue #421): how much does physics uncertainty change the true ranking? [EXPERIMENTAL]

If Push-T's physics parameters are uncertain, the "true" ranking of policies is a distribution. This runs the
physics oracle on the same pool and start states under sampled physics and compares each run with Modo's default
physics:

* **Samples.** Each sample scales Push-T's sliding and turning friction loss and damping (``fl_xy``, ``damp_xy``,
  ``fl_yaw``, ``damp_yaw``) and the block's contact friction (``mu``) by the ratio of one bootstrap replicate of
  the real-to-sim fit to its point estimate (``benchmarks/physics_intervals.py``, ``--intervals``). Relative factors
  are used because the fit identifies ratios better than absolute values; replicates keep the parameters'
  correlation. ``--mass-range LO HI`` also scales the block's density by a factor drawn uniformly in [LO, HI]
  (no default: the real-to-sim fit has no mass).
* **Physics only changes for the ground truth.** The scripted planners keep planning on Modo's default scene
  (``policy_xml``), as a real controller plans with its nominal model.
* **Report.** Per sample, Spearman and Kendall tau-b of the policies' true mean coverages against default physics and
  the policies whose rank moves (the comparison of ``benchmarks/control_rate.py``); per policy, the range of ranks
  over samples; and verdict flips: the share of (policy, start state) episodes whose pass or fail differs from
  default physics.

    python benchmarks/randomised_oracle.py --intervals physics_intervals.json --policies kit/policies/*.pt \\
        --expert-eps 0 0.25 0.5 --samples 20 --seeds 30 --out-dir runs/randomised_oracle

Sample ``k``'s result is written to ``OUT_DIR/sample_<k>.json`` (sample 0 is default physics) and skipped when it
exists, so an interrupted run continues; ``OUT_DIR/randomised_oracle.json`` holds the report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT))

from control_rate import base_name, compare, pool_specs  # noqa: E402

from modo_sim.bench.resume import write_json  # noqa: E402
from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH  # noqa: E402

PARAMS = ("fl_xy", "damp_xy", "fl_yaw", "damp_yaw", "mu")


def factors_from_intervals(doc: dict[str, Any], n: int, seed: int = 0,
                           mass_range: tuple[float, float] | None = None) -> list[dict[str, float]]:
    """``n`` samples of relative factors: bootstrap replicates divided by the point estimate (drawn with
    replacement), or, for a result without replicates, independent uniform draws within each interval."""
    rng = np.random.default_rng(seed)
    point = doc.get("point") or {k: v["point"] for k, v in doc["intervals"].items()}
    names = [p for p in PARAMS if p in point]
    if not names:
        raise ValueError("the intervals file has none of " + ", ".join(PARAMS))
    reps = doc.get("replicates") or []
    out = []
    for _ in range(int(n)):
        if reps:
            r = reps[int(rng.integers(len(reps)))]
            f = {p: float(r[p] / point[p]) for p in names}
        else:
            f = {p: float(rng.uniform(doc["intervals"][p]["low"], doc["intervals"][p]["high"]) / point[p])
                 for p in names}
        if mass_range is not None:
            f["density"] = float(rng.uniform(*mass_range))
        out.append(f)
    return out


def scene_xml(factors: dict[str, float]) -> str:
    """Push-T's scene with its block physics scaled by ``factors``."""
    x = DEFAULT_SCENE_PATH.read_text()

    def scale(m: re.Match, key: str) -> str:
        return f'{m.group(1)}{float(m.group(2)) * factors.get(key, 1.0):.9g}{m.group(3)}'

    for joint, damp, fl in (("t_x", "damp_xy", "fl_xy"), ("t_y", "damp_xy", "fl_xy"), ("t_yaw", "damp_yaw", "fl_yaw")):
        x, n1 = re.subn(rf'(<joint name="{joint}"[^>]*damping=")([^"]*)(")', lambda m, k=damp: scale(m, k), x)
        x, n2 = re.subn(rf'(<joint name="{joint}"[^>]*frictionloss=")([^"]*)(")', lambda m, k=fl: scale(m, k), x)
        if (n1, n2) != (1, 1):
            raise RuntimeError(f"the Push-T scene has no damping and friction loss on joint {joint}")
    for box in ("t_block_bar", "t_block_stem"):
        x, n1 = re.subn(rf'(<geom name="{box}"[^>]*friction=")([^" ]*)( )', lambda m: scale(m, "mu"), x)
        x, n2 = re.subn(rf'(<geom name="{box}"[^>]*density=")([^"]*)(")', lambda m: scale(m, "density"), x)
        if (n1, n2) != (1, 1):
            raise RuntimeError(f"the Push-T scene has no friction and density on {box}")
    return x


def run_sample(k: int, factors: dict[str, float] | None, specs: list[tuple], args, out: Path) -> dict:
    """The oracle's Fidelity result under sample ``k``'s physics (``None``: default physics)."""
    if out.exists():
        return json.loads(out.read_text())
    import gymnasium as gym

    from modo_sim.bench.checkpoint import Checkpoint
    from modo_sim.bench.fidelity import run_benchmark

    out.parent.mkdir(parents=True, exist_ok=True)
    env_id = "ModoPushT-v0"
    if factors is not None:
        xml = out.with_name(f"sample_{k}.xml")
        xml.write_text(scene_xml(factors))
        env_id = f"ModoPushTRandomised{k}-v0"
        if env_id in gym.registry:
            del gym.registry[env_id]
        gym.register(id=env_id, entry_point="modo_sim.env:ModoPushTEnv", max_episode_steps=300,
                     kwargs={"xml_path": str(xml)})
    settings = {"factors": factors, "specs": specs, "seeds": args.seeds, "first_seed": args.first_seed,
                "horizon": args.horizon}
    cp = Checkpoint.start(out, settings, args.resume)
    res = run_benchmark("oracle", extra_specs=specs, references=False, expert_eps=[], seeds=args.seeds,
                        first_seed=args.first_seed, horizon=args.horizon, env_id=env_id, bootstrap=0, checkpoint=cp,
                        policy_xml=str(DEFAULT_SCENE_PATH), verbose=not args.quiet)
    res["summary"]["physics_factors"] = factors
    write_json(out, res, newline=True)
    return res


def report(results: dict[int, dict]) -> dict:
    """Rank stability and verdict flips of every sample against sample 0 (default physics)."""
    from modo_sim.bench.metrics import SUCCESS_COVERAGE

    cmp = compare(results, describe=lambda k: {"physics_factors": results[k]["summary"].get("physics_factors")})
    samples = cmp.pop("rates")
    names = cmp["policies"]
    ranks = {n: [] for n in names}
    for s in samples.values():
        cov = s["physics_vs_base"]["mean_coverage"]
        order = sorted(names, key=lambda n: -cov[n])
        for i, n in enumerate(order):
            ranks[n].append(i + 1)
    base = {base_name(r["policy"]): np.array(r["gt_final_coverage_per_seed"]) >= SUCCESS_COVERAGE
            for r in results[0]["policies"]}
    flips = {}
    for k, res in sorted(results.items()):
        if k == 0:
            continue
        cur = {base_name(r["policy"]): np.array(r["gt_final_coverage_per_seed"]) >= SUCCESS_COVERAGE
               for r in res["policies"]}
        per = {n: float(np.mean(cur[n] != base[n])) for n in names}
        flips[str(k)] = {"episode_flip_rate": float(np.mean([per[n] for n in names])), "per_policy": per}
    sp = [s["physics_vs_base"]["spearman"] for k, s in samples.items() if k != "0"]
    return {"base": "default physics (sample 0)", "policies": names, "samples": samples,
            "rank_range": {n: [min(r), max(r)] for n, r in ranks.items()}, "verdict_flips": flips,
            "summary": {"n_samples": len(sp), "spearman_min": min(sp) if sp else None,
                        "spearman_median": float(np.median(sp)) if sp else None,
                        "mean_episode_flip_rate": float(np.mean([f["episode_flip_rate"] for f in flips.values()]))
                        if flips else None}}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--intervals", type=Path, required=True, help="result of benchmarks/physics_intervals.py")
    p.add_argument("--mass-range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--policies", nargs="*", default=[], help="Diffusion Policy checkpoints")
    p.add_argument("--expert-eps", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    p.add_argument("--no-references", action="store_true")
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--first-seed", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    specs = pool_specs(a.policies, a.expert_eps, not a.no_references)
    if len(specs) < 3:
        p.error("need at least three policies")
    factors = factors_from_intervals(json.loads(a.intervals.read_text()), a.samples, a.sample_seed,
                                     tuple(a.mass_range) if a.mass_range else None)
    results = {0: run_sample(0, None, specs, a, a.out_dir / "sample_0.json")}
    for k, f in enumerate(factors, start=1):
        results[k] = run_sample(k, f, specs, a, a.out_dir / f"sample_{k}.json")
    rep = report(results)
    rep["command"] = " ".join(sys.argv if argv is None else ["randomised_oracle.py", *argv])
    write_json(a.out_dir / "randomised_oracle.json", rep, indent=2, newline=True)
    s = rep["summary"]
    print(f"{s['n_samples']} samples: Spearman vs default physics min {s['spearman_min']}, median "
          f"{s['spearman_median']}; mean episode verdict flip rate {s['mean_episode_flip_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
