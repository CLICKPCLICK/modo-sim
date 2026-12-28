# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Merge chaos-map part files and compute the verdict ceiling: the best episode kappa any evaluator can reach.

``benchmarks/chaos_map.py`` reruns each (policy, start state) episode with the block moved by a sub-millimetre amount
and records whether the physics verdict (success = coverage >= 0.95) flips. Long chaos maps are split over several
runs (different start-state ranges or policies). This script merges such part files, refusing parts made with
different settings, and reports per policy and for the whole track:

* ``flip_rate``: the share of start states whose success flips between the copies;
* ``agreement_ceiling`` and ``kappa_ceiling``: the episode agreement and Cohen's kappa of the best possible
  evaluator, one that knows each episode's success probability ``p`` over the imperceptible perturbations but not
  which copy happens (see ``verdict_ceiling``).

A world model's verdict kappa (``summary.verdicts.kappa``) should be read against ``kappa_ceiling``, not against 1.

    python benchmarks/chaos_merge.py part_a.json part_b.json --out chaos_merged.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SETTINGS = ("horizon", "copies", "radius_m", "yaw_deg", "env_id", "planner_scene", "mujoco_version", "success_coverage")
SUCCESS_COVERAGE = 0.95


def verdict_ceiling(success_rates) -> dict:
    """Agreement and kappa ceilings for episodes whose physics verdict is a coin with these success probabilities.

    Each episode passes in physics with probability ``p`` (the share of its perturbed copies that succeed). The best
    evaluator predicts the more likely verdict: pass if ``p > 0.5``, fail if ``p < 0.5`` (either at 0.5, counted as a
    half pass). Its expected agreement is the mean of ``max(p, 1 - p)``. With the physics pass rate
    ``g = mean(p)`` and its own pass rate ``w``, chance agreement is ``g w + (1 - g)(1 - w)`` and the kappa ceiling is
    ``(agreement - chance) / (1 - chance)``. Episodes that never flip (``p`` 0 or 1) are agreed with certainty, so with
    no flips both ceilings are 1 (kappa is undefined, None, when every verdict is the same).
    """
    p = np.asarray(success_rates, float)
    if p.size == 0:
        return {"episodes": 0, "agreement_ceiling": None, "kappa_ceiling": None}
    agree = float(np.mean(np.maximum(p, 1 - p)))
    w = float(np.mean(np.where(p > 0.5, 1.0, np.where(p < 0.5, 0.0, 0.5))))
    g = float(p.mean())
    chance = g * w + (1 - g) * (1 - w)
    kappa = None if chance >= 1.0 - 1e-12 else (agree - chance) / (1 - chance)
    return {"episodes": int(p.size), "agreement_ceiling": agree, "kappa_ceiling": kappa,
            "physics_pass_rate": g, "flip_rate": float(np.mean((p > 0) & (p < 1)))}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge(paths: list[str | Path]) -> dict:
    """Merge part files of ``chaos_map.py`` into one result with per-policy and track ceilings.

    Raises ValueError if the parts differ in any of ``SETTINGS`` or hold the same (policy, start state) with
    different outcomes.
    """
    parts = [(Path(p), json.loads(Path(p).read_text())) for p in paths]
    if not parts:
        raise ValueError("no part files given")
    ref_path, ref = parts[0]
    for path, d in parts[1:]:
        diff = [k for k in SETTINGS if d.get(k) != ref.get(k)]
        if diff:
            raise ValueError(f"{path.name} was made with different settings than {ref_path.name}: "
                             + ", ".join(f"{k} {d.get(k)!r} vs {ref.get(k)!r}" for k in diff))
    seeds: dict[str, dict[int, dict]] = {}
    for path, d in parts:
        for row in d["policies"]:
            mine = seeds.setdefault(row["policy"], {})
            for s in row["per_seed"]:
                old = mine.get(s["seed"])
                if old is not None and old["coverage"] != s["coverage"]:
                    raise ValueError(f"{path.name}: policy {row['policy']} start state {s['seed']} differs from an "
                                     "earlier part with the same settings")
                mine[s["seed"]] = s
    policies, all_p = [], []
    for name, per in seeds.items():
        rows = [per[k] for k in sorted(per)]
        p = [r["success_rate"] for r in rows]
        all_p += p
        spread = [r["coverage_spread"] for r in rows]
        policies.append({"policy": name, "per_seed": rows, "seeds": len(rows),
                         "flip_rate": float(np.mean([r["success_flips"] for r in rows])),
                         "mean_coverage_spread": float(np.mean(spread)),
                         "median_coverage_spread": float(np.median(spread)),
                         "ceiling": verdict_ceiling(p)})
    return {"description": "Merged chaos map: per policy and for the whole track, the share of start states whose "
                           "physics verdict flips under sub-millimetre block perturbations, and the agreement and "
                           "kappa ceilings of the best possible evaluator (benchmarks/chaos_merge.py).",
            **{k: ref.get(k) for k in SETTINGS},
            "parts": [{"file": str(path), "sha256": _sha256(path), "seeds": d.get("seeds"),
                       "first_seed": d.get("first_seed"), "policies": [r["policy"] for r in d["policies"]]}
                      for path, d in parts],
            "policies": policies, "track": verdict_ceiling(all_p)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("parts", nargs="+", type=Path, help="chaos_map.py output files")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    res = merge(a.parts)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for r in res["policies"]:
        c = r["ceiling"]
        k = "undefined" if c["kappa_ceiling"] is None else f"{c['kappa_ceiling']:.2f}"
        print(f"{r['policy']:28s} {r['seeds']:4d} start states  flip rate {r['flip_rate']:.2f}  "
              f"agreement ceiling {c['agreement_ceiling']:.3f}  kappa ceiling {k}")
    t = res["track"]
    k = "undefined" if t["kappa_ceiling"] is None else f"{t['kappa_ceiling']:.2f}"
    print(f"{'track':28s} {t['episodes']:4d} episodes      flip rate {t['flip_rate']:.2f}  "
          f"agreement ceiling {t['agreement_ceiling']:.3f}  kappa ceiling {k}")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
