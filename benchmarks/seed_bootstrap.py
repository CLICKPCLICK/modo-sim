"""Headline score over world-model training seeds, with a two-level bootstrap interval.

Give the result files of one benchmark run with different world-model seeds (same policies, same start
states). Prints the mean score, the spread between seeds, and a 95% interval that resamples both seeds and
start states (see ``modo_sim.bench.seeds``). Nothing in the result files is changed.

    python benchmarks/seed_bootstrap.py research/results/push_t/fidelity_wm_big_mix20_s*_80seeds_kaggle_run75*.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modo_sim.bench.seeds import STATS, VERDICT_STATS, seed_bootstrap, verdict_seed_bootstrap


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--pick-place", action="store_true", help="Use per-seed success (pick-and-place results).")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    results = [json.loads(f.read_text()) for f in a.files]
    keys = ("gt_success_per_seed", "wm_success_per_seed") if a.pick_place else (
        "gt_final_coverage_per_seed", "wm_final_coverage_per_seed")
    out = {"files": [str(f) for f in a.files]}
    for pool in ("all", "core"):
        r = seed_bootstrap(results, *keys, n_boot=a.n_boot, pool=pool)
        out[pool] = r
        print(f"[{pool}] {r['n_models']} models x {r['n_starts']} start states x {r['n_policies']} policies, "
              f"{r['n_boot']} resamples")
        for k in STATS:
            sd = r["seed_sd"][k]
            ci = r["ci"][k]
            print(f"  {k:13s} mean {r['point'][k]:.3f}  between-seed sd {'n/a' if sd is None else f'{sd:.3f}'}  "
                  f"95% [{ci[0]:.3f}, {ci[1]:.3f}]  dropped {r['n_dropped'][k]}" if ci else f"  {k}: undefined")
        if not a.pick_place:
            v = verdict_seed_bootstrap(results, gt_key=keys[0], wm_key=keys[1], n_boot=a.n_boot, pool=pool)
            out[pool + "_verdicts"] = v
            for k in VERDICT_STATS:
                ci = v["ci"][k]
                print(f"  {k:15s} mean {v['point'][k]:.3f}  95% [{ci[0]:.3f}, {ci[1]:.3f}]  dropped {v['n_dropped'][k]}"
                      if ci else f"  {k}: undefined")
    print(f"paired check: {', '.join(out['all']['paired_check']['checked'])}"
          f"; not recorded: {', '.join(out['all']['paired_check']['unchecked']) or 'none'}")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
