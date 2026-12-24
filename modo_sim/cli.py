# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""``modo-eval``: score a world model on the Modo Fidelity Benchmark with one command.

    pip install "modo-sim[train]"
    modo-eval --world-model my_package.my_module:MyWorldModel           # a quick 5-minute check
    modo-eval --world-model my_package.my_module:MyWorldModel --track mixed

It downloads the public policy kit from Hugging Face, checks that the world model follows the API,
runs the chosen track (the same policies and start states as the leaderboard), prints a plain
verdict, writes the result JSON and prints a link to the leaderboard's submit form, already filled in.

``--world-model`` takes a ``package.module:Class`` (built with no arguments), a World Model v0
``wm.pt`` path, ``kit`` (the reference world model in the kit), ``oracle`` or ``frozen``.

Tasks: the tracks are Push-T (``ModoPushT-v0``) only. Push-L, posts and pick-and-place have their own
scripts (``benchmarks/fidelity.py --env-id ...`` and ``python -m modo_sim.bench.pick_place_fidelity``).

Security: a ``package.module:Class`` is imported and a ``.pt`` checkpoint is unpickled, so both can run
code. Score only world models whose source you trust.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlencode

KIT_REPO = "clickpclick/modo-fidelity-kit"
SUBMIT_URL = "https://clickpclick.github.io/modo-website/benchmark/submit/"

# Official tracks (benchmarks/LEADERBOARD.md); "quick" is a smoke test, not a leaderboard track.
TRACKS: dict[str, dict] = {
    "quick": {"steps": (10000, 50000, 100000), "expert_eps": (), "seeds": 5,
              "about": "3 Diffusion Policy checkpoints + random + hold, 5 start states. A smoke test, not a leaderboard track."},
    "mixed": {"steps": (10000, 30000, 50000, 70000, 90000), "expert_eps": (0.0, 0.25, 0.5), "seeds": 30,
              "about": "Mixed-family track: 5 Diffusion Policy checkpoints, the scripted planner at noise 0, 0.25, 0.5, "
                       "random, hold (10 policies, 30 start states)."},
    "gpu": {"steps": tuple(range(10000, 100001, 10000)), "expert_eps": (), "seeds": 50,
            "about": "GPU track: 10 Diffusion Policy checkpoints + random + hold, 50 start states."},
}


def kit_files(track: str, need_world_model: bool) -> list[str]:
    files = [f"policies/dp_pusht_state_step{s}.pt" for s in TRACKS[track]["steps"]] + ["config.json"]
    return files + (["world_model/wm.pt"] if need_world_model else [])


def download_kit(track: str, need_world_model: bool, kit_dir: Path | None) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit('modo-eval needs the training extras: pip install "modo-sim[train]"')
    return Path(snapshot_download(KIT_REPO, allow_patterns=kit_files(track, need_world_model),
                                  local_dir=str(kit_dir) if kit_dir else None))


def verdict(result: dict) -> list[str]:
    """Plain-language lines: overall agreement, swapped pairs, the largest scoring error."""
    s, rows = result["summary"], result["policies"]
    lines = [f"Spearman {s['spearman']:.2f}  MMRV {s['mmrv']:.3f}  mean gap {s['mean_abs_gap']:.3f}  "
             f"({s['n_policies']} policies, {s['seeds']} start states)"]
    ci = s.get("ci95", {}).get("spearman")
    if ci:
        lines.append(f"95% interval for Spearman: [{ci[0]:.2f}, {ci[1]:.2f}]")
    swaps = [(a["policy"], b["policy"]) for a in rows for b in rows
             if a["gt_final_coverage"] > b["gt_final_coverage"] + 0.02 and a["wm_final_coverage"] < b["wm_final_coverage"]]
    if swaps:
        lines.append(f"Out of order ({len(swaps)} pairs more than 0.02 apart in physics; first is better in physics):")
        lines += [f"  {a}  vs  {b}" for a, b in swaps[:8]]
    else:
        lines.append("Same order as physics for every pair more than 0.02 apart.")
    v = s.get("verdicts")
    if v and v.get("agreement") is not None:
        k = "undefined" if v["kappa"] is None else f"{v['kappa']:.2f}"
        fp = "n/a" if v["false_pass_rate"] is None else f"{v['false_pass_rate']:.2f}"
        ff = "n/a" if v["false_fail_rate"] is None else f"{v['false_fail_rate']:.2f}"
        lines.append(f"Episode verdicts (pass = coverage >= {v.get('threshold', 0.95)}): agree {v['agreement']:.2f} "
                     f"(chance {v['chance_agreement']:.2f}, kappa {k}), false pass {fp}, false fail {ff}, "
                     f"pass-rate bias {v['pass_rate_bias']:+.2f}")
    worst = max(rows, key=lambda r: abs(r["wm_final_coverage"] - r["gt_final_coverage"]))
    d = worst["wm_final_coverage"] - worst["gt_final_coverage"]
    lines.append(f"Largest scoring error: {worst['policy']}, {'over' if d > 0 else 'under'}-rated by {abs(d):.2f} "
                 f"(imagined {worst['wm_final_coverage']:.2f}, true {worst['gt_final_coverage']:.2f}).")
    return lines


def submit_link(result: dict) -> str:
    s = result["summary"]
    return SUBMIT_URL + "?" + urlencode({"model_name": s["world_model"], "spearman": f"{s['spearman']:.3f}",
                                          "mmrv": f"{s['mmrv']:.3f}"})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="modo-eval", description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Tracks:\n" + "\n".join(f"  {k:6s} {v['about']}" for k, v in TRACKS.items()))
    p.add_argument("--world-model", required=True,
                   help="package.module:Class, path/to/wm.pt, 'kit' (reference model), 'oracle' or 'frozen'")
    p.add_argument("--track", choices=list(TRACKS), default="quick")
    p.add_argument("--seeds", type=int, default=None, help="Override the track's number of start states.")
    p.add_argument("--workers", type=int, default=2, help="Policies evaluated in parallel processes.")
    p.add_argument("--velocity", choices=["diff", "learned"], default="diff",
                   help="Velocities for policies inside the world model (see the benchmark docs).")
    p.add_argument("--protocol", choices=["1.0", "v0.2", "matched"], default="1.0",
                   help="1.0 (default, Fidelity Protocol 1.0: each policy kept in step with its physics episode when "
                        "imagination begins, core metrics reported), v0.2 (the same rollouts), or matched (legacy "
                        "v0.1, used by the older leaderboard tables).")
    p.add_argument("--out", type=Path, default=Path("modo_eval_result.json"))
    p.add_argument("--kit-dir", type=Path, default=None, help="Where to keep the downloaded kit (default: HF cache).")
    p.add_argument("--gt-cache", type=Path, default=Path(".modo_gt_cache"),
                   help="Cache of physics rollouts, reused across world models.")
    p.add_argument("--skip-check", action="store_true", help="Skip the API check before the run.")
    args = p.parse_args(argv)

    from modo_sim.bench.check import check
    from modo_sim.bench.fidelity import run_benchmark

    track = TRACKS[args.track]
    print(f"modo-eval: track '{args.track}': {track['about']}", flush=True)
    if args.seeds:
        print(f"  (start states set to {args.seeds} by --seeds)", flush=True)
    kit = download_kit(args.track, args.world_model == "kit", args.kit_dir)
    wm_spec = str(kit / "world_model" / "wm.pt") if args.world_model == "kit" else args.world_model

    if not args.skip_check:
        print("Checking the world model against the API...", flush=True)
        rep = check(wm_spec, episodes=2, steps=20)
        for w in rep.get("warnings", []):
            print("  warning:", w)
        if not rep.get("ok", False):
            for e in rep.get("errors", []):
                print("  error:", e)
            print("The world model failed the API check; fix the errors above (or pass --skip-check).")
            return 1

    t0 = time.time()
    policies = [kit / "policies" / f"dp_pusht_state_step{s}.pt" for s in track["steps"]]
    result = run_benchmark(wm_spec, policies=policies, expert_eps=track["expert_eps"],
                           seeds=args.seeds or track["seeds"], workers=args.workers, batch=True,
                           velocity=args.velocity, gt_cache=args.gt_cache, protocol=args.protocol)
    result["summary"]["track"] = args.track
    args.out.write_text(json.dumps(result, indent=2))

    print(f"\nDone in {time.time() - t0:.0f} s. Result: {args.out}\n")
    print("\n".join(verdict(result)))
    if args.track == "quick":
        print("\nThis was the quick check. For a leaderboard entry run --track mixed (or gpu).")
    else:
        print(f"\nSubmit it to the leaderboard (fields already filled in):\n  {submit_link(result)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
