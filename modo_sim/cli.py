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

Tasks: ``--env-id`` picks the task. The leaderboard tracks are Push-T (``ModoPushT-v0``). Push-L
(``ModoPushL-v0``), Push-T with posts (``ModoPushTPosts-v0``), Push-U (``ModoPushU-v0``), the contact-rich
Push-T (``ModoPushTContact-v0``) and Push-T with a random target (``ModoPushTGoal-v0``) have ``quick`` and ``mixed`` tracks with a scripted-planner pool, because their
Diffusion Policy checkpoints are not in the Fidelity Kit. ``--track pushu`` adds behaviour-cloning policies trained
on Push-U demonstrations, built on the first run and cached (``modo_sim.bench.pushu_pool``). These are not
leaderboard tracks. Pick-and-place has its own script (``python -m modo_sim.bench.pick_place_fidelity``).

Security: a ``package.module:Class`` is imported and a ``.pt`` checkpoint is unpickled, so both can run
code. Score only world models whose source you trust.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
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
    # issue #95: 20 policies in 4 families (Diffusion Policy, planner, scheduled-noise planner, shooting MPC)
    "mixed-large": {"steps": (10000, 20000, 30000, 50000, 70000, 90000), "expert_eps": (0.0, 0.25, 0.5, 0.75),
                    "extra": (("sched", "ramp", 1.0), ("sched", "decay", 1.0), ("sched", "burst", 1.0),
                              ("sched", "late", 1.0), ("mpc", 16, 10), ("mpc", 32, 12), ("mpc", 64, 16),
                              ("mpc", 128, 20)),
                    "seeds": 30,
                    "about": "Large mixed track: 6 Diffusion Policy checkpoints, the scripted planner at noise 0, 0.25, "
                             "0.5, 0.75, the planner with scheduled noise (ramp, decay, burst, late), shooting MPC at 4 "
                             "budgets, random, hold (20 policies, 30 start states). Not a leaderboard track."},
    "gpu": {"steps": tuple(range(10000, 100001, 10000)), "expert_eps": (), "seeds": 50,
            "about": "GPU track: 10 Diffusion Policy checkpoints + random + hold, 50 start states."},
    # issue #253 [EXPERIMENTAL]: full-length Push-T episodes, where compounding errors are larger.
    "mixed-long": {"steps": (10000, 30000, 50000, 70000, 90000), "expert_eps": (0.0, 0.25, 0.5), "seeds": 40,
                   "horizon": 300, "experimental": True,
                   "about": "[EXPERIMENTAL] Long-horizon track: the mixed pool (10 policies) on full 300-step Push-T "
                            "episodes, 40 start states. About 2.7 times the cost of mixed. Not a leaderboard track."},
    "heldout": {"steps": (10000, 30000, 50000, 70000, 90000), "expert_eps": (0.0, 0.25, 0.5), "seeds": 30,
                "cem_eps": (0.0, 0.5), "chase_eps": (0.0,),
                "about": "Mixed track plus a held-out family no world model was trained on (CEM planner at noise 0 and "
                         "0.5, chase rule): 13 policies, 30 start states. Not a leaderboard track."},
    # issue #254: the same pools for state-based models, which get the true context states instead of frames
    "quick-state": {"steps": (10000, 50000, 100000), "expert_eps": (), "seeds": 5, "state": True,
                    "about": "[EXPERIMENTAL] the quick pool for state-based models (true context states instead of "
                             "frames). A smoke test, not a leaderboard track."},
    "mixed-state": {"steps": (10000, 30000, 50000, 70000, 90000), "expert_eps": (0.0, 0.25, 0.5), "seeds": 30,
                    "state": True,
                    "about": "[EXPERIMENTAL] the mixed-family pool for state-based models (true context states "
                             "instead of frames; 10 policies, 30 start states). Not a leaderboard track."},
}
STATE_REFERENCES = ("oracle", "oracle-true-velocity", "frozen")  # already receive the context states


PUSHT = "ModoPushT-v0"

# Tracks for the other push tasks: the scripted planner at graded noise, plus random and hold. They need no
# download from the kit. Not leaderboard tracks: the Push-L and posts leaderboard rows use Diffusion Policy
# checkpoints as well (see benchmarks/LEADERBOARD.md).
PLANNER_TRACKS: dict[str, dict] = {
    "quick": {"steps": (), "expert_eps": (0.0, 0.5), "seeds": 5,
              "about": "scripted planner at noise 0 and 0.5 + random + hold, 5 start states. A smoke test."},
    "mixed": {"steps": (), "expert_eps": (0.0, 0.25, 0.5, 0.75), "seeds": 30,
              "about": "scripted planner at noise 0, 0.25, 0.5, 0.75 + random + hold (6 policies, 30 start states)."},
}
PUSHU = "ModoPushU-v0"
# The Push-U track (issue #94): behaviour-cloning checkpoints trained on Push-U expert demonstrations, built
# locally by modo_sim.bench.pushu_pool (no download), the scripted planner at graded noise, random and hold.
PUSHU_TRACKS: dict[str, dict] = {
    "pushu": {"steps": (), "bc_epochs": (5, 20, 60, 200), "expert_eps": (0.0, 0.25, 0.5, 0.75), "seeds": 30,
              "about": "Push-U track: 4 behaviour-cloning checkpoints trained on Push-U expert demonstrations "
                       "(built once on this machine), the scripted planner at noise 0, 0.25, 0.5, 0.75, random, hold "
                       "(10 policies, 30 start states). Not a leaderboard track."},
}
PUSHT_GOAL = "ModoPushTGoal-v0"
GOAL_TRACKS = {
    "goal": {"steps": (), "gbc_epochs": (5, 20, 60, 200), "expert_eps": (0.0, 0.25, 0.5), "seeds": 30,
             "about": "Random-goal Push-T track: 4 goal-conditioned behaviour-cloning checkpoints trained on expert "
                      "demonstrations with random targets (built once on this machine), the scripted planner at noise "
                      "0, 0.25, 0.5, random, hold (9 policies, 30 start states). Not a leaderboard track."},
}
# ModoPushTGoal-v0 draws its target at reset; physics, imagination, the planners and the score all use it.
ARM = "ModoArmPushT-v0"
ARM_TRACKS = {
    "arm": {"steps": (), "expert_eps": (0.0, 0.25, 0.5, 0.75), "seeds": 30,
            "about": "[EXPERIMENTAL] SO-ARM100 arm pushing the T through inverse kinematics: the scripted planner "
                     "at noise 0, 0.25, 0.5, 0.75 + random + hold (6 policies, 30 start states). Not a leaderboard "
                     "track."},
}
PATCHES = "ModoPushTPatches-v0"
PATCHES_TRACKS = {
    "patches": {"steps": (), "expert_eps": (0.0, 0.25, 0.5, 0.75), "seeds": 30,
                "about": "[EXPERIMENTAL] Push-T with a high- and a low-friction table patch: the scripted planner at "
                         "noise 0, 0.25, 0.5, 0.75 + random + hold (6 policies, 30 start states). Not a leaderboard "
                         "track."},
}
ENV_IDS = (PUSHT, "ModoPushL-v0", "ModoPushTPosts-v0", PUSHU, "ModoPushTContact-v0", "ModoPushTGoal-v0", ARM, PATCHES)
PICK_PLACE = "ModoPickPlace-v1"  # scored by modo_sim.bench.pick_place_fidelity, not by tracks
PICK_PLACE_SEEDS, PICK_PLACE_HORIZON = 30, 100  # the defaults of python -m modo_sim.bench.pick_place_fidelity
BC_TRACKS = {
    "bc": {"steps": (), "bc_grid": {"sizes": (10, 40, 160), "noises": (0.0, 0.3)}, "expert_eps": (0.0, 0.5),
           "seeds": 30,
           "about": "Push-T behaviour-cloning pool: 6 BC policies trained on scripted-expert data of 3 sizes x 2 "
                    "action-noise levels (built once on this machine), the scripted planner at noise 0 and 0.5, "
                    "random, hold (10 policies, 30 start states). Not a leaderboard track."},
}
TRACK_ENV = {"pushu": PUSHU, "goal": PUSHT_GOAL, "arm": ARM, "patches": PATCHES}  # tracks that belong to one task


def tracks_for(env_id: str) -> dict[str, dict]:
    """The tracks ``modo-eval`` offers for a task: the leaderboard tracks for Push-T, planner pools otherwise."""
    if env_id not in ENV_IDS:
        raise ValueError(f"modo-eval supports {', '.join(ENV_IDS)}; got {env_id!r}")
    if env_id == PUSHU:
        return {**PLANNER_TRACKS, **PUSHU_TRACKS}
    if env_id == ARM:
        return ARM_TRACKS
    if env_id == PATCHES:
        return {**PLANNER_TRACKS, **PATCHES_TRACKS}
    if env_id == PUSHT_GOAL:
        return {**PLANNER_TRACKS, **GOAL_TRACKS}
    return {**TRACKS, **BC_TRACKS} if env_id == PUSHT else PLANNER_TRACKS


REFERENCE_POLICIES = ("random", "hold")
WORLD_MODEL_FORMS = (
    ("package.module:Class", "your own model, a WorldModelAPI subclass importable from the working folder"),
    ("path/to/wm.pt", "a Modo World Model v0 checkpoint"),
    ("kit", "the reference world model from the Fidelity Kit (Push-T)"),
    ("oracle", "the physics oracle (upper reference)"),
    ("frozen", "a world that never moves (lower reference)"),
    ("plugin:NAME", "a model another installed package registers (entry point modo_sim.world_models)"),
)


def state_spec(spec: str) -> str:
    """The world-model spec used on a state track: ``state:`` + spec, which hands the model the true context
    states (``StateContext``); the built-in references already receive them and stay as they are."""
    return spec if spec in STATE_REFERENCES or spec.startswith("state:") else "state:" + spec


def track_policies(track: dict) -> list[str]:
    """Policy names a track runs, in the benchmark's order (references last)."""
    names = [f"dp_pusht_state_step{s}" for s in track.get("steps", ())]
    names += [f"bc_epochs{e}" for e in track.get("bc_epochs", ())]
    if track.get("bc_grid"):
        from modo_sim.bench.pusht_bc_pool import policy_names

        names += policy_names(track["bc_grid"]["sizes"], track["bc_grid"]["noises"])
    names += [f"gbc_epochs{e}" for e in track.get("gbc_epochs", ())]
    names += [f"expert_eps{e:g}" for e in track.get("expert_eps", ())]
    names += [f"cem_eps{e:g}" for e in track.get("cem_eps", ())]
    names += [f"chase_eps{e:g}" for e in track.get("chase_eps", ())]
    names += ["_".join(str(x) for x in spec) for spec in track.get("extra", ())]
    return names + list(REFERENCE_POLICIES)


def track_cost(track: dict, seeds: int | None = None) -> int:
    """Episode steps a track runs: policies x start states x horizon (each in physics and in the world model)."""
    return len(track_policies(track)) * int(seeds or track["seeds"]) * int(track.get("horizon", 150))


def _k(x) -> str:
    return "undefined" if x is None else f"{x:.3f}"


def list_text() -> str:
    """What ``modo-eval list`` prints: tasks, their tracks with policy and start-state counts, model forms."""
    lines = ["Tasks and tracks (policies x start states, horizon):"]
    for env_id in ENV_IDS:
        lines.append(f"  {env_id}")
        for name, t in tracks_for(env_id).items():
            lines.append(f"    {name:12s} {len(track_policies(t)):2d} policies x {t['seeds']:2d} start states, "
                         f"{t.get('horizon', 150)} steps")
    lines.append("World model forms (--world-model):")
    lines += [f"  {form:22s} {about}" for form, about in WORLD_MODEL_FORMS]
    from modo_sim.plugins import list_lines

    lines += list_lines()
    return "\n".join(lines)


def kit_files(track: str, need_world_model: bool) -> list[str]:
    """Files of the Push-T Fidelity Kit that a track needs (policy checkpoints, config, optionally the model)."""
    steps = {**TRACKS, **BC_TRACKS}[track].get("steps", ())   # the bc track uses no kit policies, only its model
    files = [f"policies/dp_pusht_state_step{s}.pt" for s in steps] + ["config.json"]
    return files + (["world_model/wm.pt"] if need_world_model else [])


def download_kit(track: str, need_world_model: bool, kit_dir: Path | None) -> Path:
    """Download (or reuse from the cache) the Push-T kit files the track needs; return the local folder.

    In offline mode (``MODO_OFFLINE=1`` or ``HF_HUB_OFFLINE=1``, issue #494) nothing is downloaded and a missing file
    ends the run with a message that names it."""
    from modo_sim.offline import MissingAssetError, fetch_files

    try:
        return fetch_files(KIT_REPO, kit_files(track, need_world_model), local_dir=kit_dir)
    except ImportError:
        sys.exit('modo-eval needs the training extras: pip install "modo-sim[train]"')
    except MissingAssetError as e:
        sys.exit(f"modo-eval: {e}")


def prefetch(argv: list[str]) -> int:
    """``modo-eval prefetch``: download what later offline runs need into the local cache (issue #494)."""
    p = argparse.ArgumentParser(prog="modo-eval prefetch",
                                description="Download the Fidelity Kit files of the given tracks (and hf:// world "
                                            "models) into the local cache, so that later runs work offline with "
                                            "MODO_OFFLINE=1.")
    p.add_argument("--track", nargs="+", default=["quick"], choices=sorted({**TRACKS, **BC_TRACKS}),
                   help="Tracks whose kit files to fetch (default: quick).")
    p.add_argument("--world-model", nargs="*", default=[],
                   help="Also fetch these world models: kit (the kit's World Model v0) or hf://owner/repo/file[@rev].")
    p.add_argument("--kit-dir", type=Path, default=None, help="Put the kit files in this folder instead of the cache.")
    args = p.parse_args(argv)
    from modo_sim.offline import is_offline

    if is_offline():
        print("modo-eval prefetch: MODO_OFFLINE or HF_HUB_OFFLINE is set; unset it to download", file=sys.stderr)
        return 1
    need_wm = "kit" in args.world_model
    for i, track in enumerate(args.track):
        folder = download_kit(track, need_wm and i == 0, args.kit_dir)
        print(f"{track}: {len(kit_files(track, need_wm and i == 0))} kit file(s) in {folder}")
    for spec in args.world_model:
        if spec.startswith("hf://"):
            from modo_sim.bench.hub import download

            print(f"{spec}: {download(spec)}")
        elif spec != "kit":
            p.error(f"--world-model takes kit or hf://... (a local file needs no prefetch), got {spec!r}")
    print("Done: runs with these tracks now work offline (MODO_OFFLINE=1).")
    return 0


def verdict(result: dict) -> list[str]:
    """Plain-language lines: core-pool ranking first, then all policies, swapped pairs, verdicts, largest error."""
    s, rows = result["summary"], result["policies"]
    lines = []
    core = s.get("core") or {}
    if core.get("spearman") is not None and core.get("n_policies", 0) >= 3:
        cci = (core.get("ci95") or {}).get("spearman")
        lines.append(f"Core pool ({core['n_policies']} policies, without {', '.join(core.get('excluded', [])) or 'nothing'}): "
                     f"Spearman {core['spearman']:.2f}" + (f" [{cci[0]:.2f}, {cci[1]:.2f}]" if cci else "")
                     + f", MMRV {core['mmrv']:.3f}")
    ci = s.get("ci95", {}).get("spearman")
    lines.append(f"All {s['n_policies']} policies: Spearman {s['spearman']:.2f}"
                 + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")
                 + f"  MMRV {s['mmrv']:.3f}  mean gap {s['mean_abs_gap']:.3f}  ({s['seeds']} start states)")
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
        vci = v.get("ci95") or {}
        if vci.get("kappa") or v.get("mcc") is not None:
            kci = f" [{vci['kappa'][0]:.2f}, {vci['kappa'][1]:.2f}]" if vci.get("kappa") else ""
            fci = f" [{vci['false_fail_rate'][0]:.2f}, {vci['false_fail_rate'][1]:.2f}]" if vci.get("false_fail_rate") else ""
            mcc = "n/a" if v.get("mcc") is None else f"{v['mcc']:.2f}"
            lines.append(f"  kappa{kci}, false fail{fci} (95%, start states resampled); MCC {mcc}")
        lines += weak_verdict_warning(v)
    pee = (s.get("core") or {}).get("physics_episode_equivalent")
    if pee:
        from modo_sim.bench.metrics import pee_text
        worth = pee_text(pee)
        lines.append(f"Physics-episode equivalent: the core ranking is worth {worth} physics episodes per policy "
                     "(split-half estimate)")
    worst = max(rows, key=lambda r: abs(r["wm_final_coverage"] - r["gt_final_coverage"]))
    d = worst["wm_final_coverage"] - worst["gt_final_coverage"]
    lines.append(f"Largest scoring error: {worst['policy']}, {'over' if d > 0 else 'under'}-rated by {abs(d):.2f} "
                 f"(imagined {worst['wm_final_coverage']:.2f}, true {worst['gt_final_coverage']:.2f}).")
    return lines


def weak_verdict_warning(v: dict) -> list[str]:
    """One warning line when the model's single-episode verdicts are too unreliable to use on their own."""
    from modo_sim.bench.verdicts import WEAK_KAPPA

    kappa = v.get("kappa")
    if kappa is not None and kappa >= WEAK_KAPPA:
        return []
    k = "undefined" if kappa is None else f"{kappa:.2f}"
    return [f"Warning: episode verdicts are weak (kappa {k} < {WEAK_KAPPA}). Use this model to rank policies, "
            "not to judge whether a single episode passes."]


def submit_link(result: dict) -> str:
    """The leaderboard submit form's address with the model name, Spearman and MMRV filled in."""
    s = result["summary"]
    return SUBMIT_URL + "?" + urlencode({"model_name": s["world_model"], "spearman": f"{s['spearman']:.3f}",
                                          "mmrv": f"{s['mmrv']:.3f}"})


def _version_text() -> str:
    """Version summary for ``modo-eval --version``: modo-sim, MuJoCo and Python."""
    from modo_sim import __version__

    try:
        import mujoco

        mujoco_version = mujoco.__version__
    except ImportError:
        mujoco_version = "not installed"
    return f"modo-sim {__version__} (MuJoCo {mujoco_version}, Python {platform.python_version()})"


def ood_lines(ood: dict) -> list[str]:
    """The out-of-distribution scores (issue #472) as printed lines: one per policy, then the correlations."""
    err = ood.get("verdict_error") or {}
    lines = ["", "Out-of-distribution score (k-NN distance of the policy's physics states to the training data; "
                 "1 = typical):"]
    for name, sc in sorted(ood["scores"].items(), key=lambda kv: -kv[1]):
        e = f"   verdict error {err[name]:.2f}" if name in err else ""
        lines.append(f"  {name:28s} {sc:6.2f}{e}")

    def f(x):
        return "n/a" if x is None else f"{x:+.2f}"

    lines.append(f"Spearman of the score with verdict error {f(ood.get('spearman_with_verdict_error'))}, "
                 f"with |coverage gap| {f(ood.get('spearman_with_abs_gap'))}")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns the exit code."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["verify"]:
        from modo_sim.bench.verify import main as verify_main

        return verify_main(argv[1:])
    if argv[:1] == ["reproduce"]:
        from modo_sim.bench.reproduce import main as reproduce_main

        return reproduce_main(argv[1:])
    if argv[:1] == ["real"] or "--real" in argv:   # issue #399: score against logged real outcomes
        from modo_sim.bench.real_eval import main as real_main

        rest = argv[1:] if argv[:1] == ["real"] else ["--source" if x == "--real" else x for x in argv]
        return real_main(rest)
    if argv[:1] == ["list"]:
        print(list_text())
        return 0
    if argv[:1] == ["prefetch"]:   # issue #494
        return prefetch(argv[1:])
    if argv[:1] == ["doctor"]:   # issue #478
        from modo_sim.doctor import main as doctor_main

        return doctor_main(argv[1:])
    epilog = ("Push-T tracks (ModoPushT-v0, the leaderboard):\n"
              + "\n".join(f"  {k:6s} {v['about']}" for k, v in TRACKS.items())
              + "\nOther tasks (--env-id ModoPushL-v0, ModoPushTPosts-v0, ModoPushU-v0, ModoPushTContact-v0 or "
              + "ModoPushTGoal-v0; "
              + "scripted-planner pools, not leaderboard tracks):\n"
              + "\n".join(f"  {k:6s} {v['about']}" for k, v in PLANNER_TRACKS.items())
              + "\nPush-U (--track pushu, chooses ModoPushU-v0):\n"
              + "\n".join(f"  {k:6s} {v['about']}" for k, v in PUSHU_TRACKS.items())
              + "\nRandom-goal Push-T (--track goal, chooses ModoPushTGoal-v0):\n"
              + "\n".join(f"  {k:6s} {v['about']}" for k, v in GOAL_TRACKS.items())
              + "\nArm (--track arm, chooses ModoArmPushT-v0):\n"
              + "\n".join(f"  {k:6s} {v['about']}" for k, v in ARM_TRACKS.items())
              + "\nPush-T behaviour-cloning pool (--track bc, ModoPushT-v0):\n"
              + "\n".join(f"  {k:6s} {v['about']}" for k, v in BC_TRACKS.items())
              + "\nFriction patches (--track patches, chooses ModoPushTPatches-v0):\n"
              + "\n".join(f"  {k:7s} {v['about']}" for k, v in PATCHES_TRACKS.items())
              + "\n\nmodo-eval verify RESULT.json: recompute a result file's summary from its per-start-state data "
              + "and exit 1 on any mismatch."
              + "\nmodo-eval reproduce RESULT.json [--seeds N]: rerun a result file's recorded command and compare "
              + "it start state by start state."
              + "\nmodo-eval real --world-model M --source DIR [--out F] (or --real DIR): score M against logged real "
              + "outcomes, open loop from each real start (sources: modo-eval real --help)."
              + "\nmodo-eval doctor [--json] [--no-render]: check the installation (MuJoCo, rendering, extras, "
              + "caches, internet-free mode) and print a fix for each problem."
              + "\nmodo-eval prefetch [--track T ...] [--world-model kit hf://...]: download what offline runs "
              + "(MODO_OFFLINE=1) need.")
    p = argparse.ArgumentParser(prog="modo-eval", description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=epilog)
    p.add_argument("--version", action="version", version=_version_text())
    p.add_argument("--config", type=Path, default=None, metavar="FILE",
                   help="Read options from a YAML or JSON file; flags on the command line override it "
                        "(docs/config.md).")
    p.add_argument("--world-model", required=True,
                   help="package.module:Class, path/to/wm.pt, hf://owner/repo/path/wm.pt[@revision] (from the Hugging "
                        "Face Hub), 'kit' (reference model), 'oracle' or 'frozen'")
    p.add_argument("--track", choices=list(TRACKS) + list(PUSHU_TRACKS) + list(GOAL_TRACKS) + list(ARM_TRACKS)
                   + list(PATCHES_TRACKS) + list(BC_TRACKS),
                   default="quick",
                   help="Policy pool to run (see 'modo-eval list'). 'arm' and 'patches' are [EXPERIMENTAL]: the "
                        "ModoArmPushT-v0 and ModoPushTPatches-v0 planner tracks, not leaderboard tracks.")
    p.add_argument("--env-id", choices=list(ENV_IDS) + [PICK_PLACE], default=None,
                   help="Task (default ModoPushT-v0, or the track's own task). The other pushing tasks offer the quick "
                        f"and mixed planner tracks; {PICK_PLACE} runs pick-and-place fidelity (pick_place_v1, its own "
                        "policy pool, 30 start states; --track does not apply).")
    p.add_argument("--pool-dir", type=Path, default=None,
                   help="Cache of locally built policies (the Push-U track); default ~/.cache/modo-sim/pushu_pool.")
    p.add_argument("--seeds", type=int, default=None, help="Override the track's number of start states.")
    p.add_argument("--workers", type=int, default=2, help="Policies evaluated in parallel processes.")
    p.add_argument("--bias", action="store_true",
                   help="Also test which policies the model significantly over- or under-rates (summary['bias']).")
    p.add_argument("--velocity", choices=["diff", "learned", "sg", "kalman", "controller"], default="diff",
                   help="Velocities for policies inside the world model (see the benchmark docs).")
    p.add_argument("--camera", type=Path, default=None,
                   help="Camera model JSON (modo_sim.real.camera): the world model sees its context frames with "
                        "this camera's exposure, blur, noise and JPEG artefacts instead of clean renders.")
    p.add_argument("--protocol", choices=["1.0", "v0.2", "matched", "1.1"], default="1.0",
                   help="1.0 (default, Fidelity Protocol 1.0: each policy kept in step with its physics episode when "
                        "imagination begins, core metrics reported), v0.2 (the same rollouts), matched (legacy "
                        "v0.1, used by the older leaderboard tables), or 1.1 (DRAFT, docs/benchmark/protocol-1.1.md: "
                        "the 1.0 rollouts with the controller velocity channel; not for leaderboard entries).")
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"], default=None,
                   help="Push-T mixed track only: score on the easy, medium or hard third of its start states "
                        "(docs/benchmark/difficulty.md). Not a leaderboard track.")
    p.add_argument("--out", type=Path, default=Path("modo_eval_result.json"))
    p.add_argument("--kit-dir", type=Path, default=None, help="Where to keep the downloaded kit (default: HF cache).")
    p.add_argument("--gt-cache", type=Path, default=Path(".modo_gt_cache"),
                   help="Cache of physics rollouts, reused across world models.")
    p.add_argument("--ood-data", type=Path, default=None,
                   help="Training data of the world model (chunk_*/episode_*.npz): score how far each policy's "
                        "physics states are from it (1 = as close as the data is to itself) and print the score next "
                        "to the results (summary.ood). Off by default.")
    p.add_argument("--verdict", choices=["final", "ever"], default="final",
                   help="final (default): an episode passes if its final coverage reaches 0.95. ever: also report "
                        "verdicts that pass an episode if coverage reached 0.95 at any step (summary.verdicts_ever).")
    p.add_argument("--shift", choices=["slippery", "sticky", "heavy"], default=None,
                   help="Score under a physics shift (Push-T only): physics and the scripted planners use a scene with "
                        "the block's friction loss and damping x0.3 (slippery) or x3 (sticky), or its density x3 "
                        "(heavy), while your world model stays as trained. Runs in one process. Not a leaderboard track.")
    p.add_argument("--strict", action="store_true",
                   help="Refuse to run unless MuJoCo is the benchmark's pinned build, so a local run cannot produce "
                        "non-canonical numbers that look canonical. Every result records summary.canonical either way.")
    p.add_argument("--skip-check", action="store_true", help="Skip the API check before the run.")
    p.add_argument("--quiet", action="store_true", help="Suppress progress, keeping the final verdict.")
    p.add_argument("--summary-only", action="store_true",
                   help="Print only the summary JSON to stdout (undefined metrics become null).")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the track's policies, start states and the time estimate from the API check, then exit "
                        "without downloading the kit or running the benchmark.")
    p.add_argument("--estimate", action="store_true",
                   help="Time a short pilot of every policy (after the kit download and the API check), print the "
                        "estimated run time and exit without writing a result (exit code 3 if over --time-limit).")
    p.add_argument("--time-limit", type=float, default=None, metavar="MINUTES",
                   help="Warn when the estimated run time is over this many minutes. Without --estimate the pilot "
                        "runs first and the benchmark continues after the warning.")
    if any(a == "--config" or a.startswith("--config=") for a in argv):   # issue #448
        from modo_sim.run_config import expand_config

        from_shell = sys.argv[1:] == argv
        argv = expand_config(argv, p)
        if from_shell:   # summary.command then records the resolved options, so reproduce reruns them
            sys.argv = [sys.argv[0], *argv]
    args = p.parse_args(argv)
    if args.summary_only and args.dry_run:
        p.error("--summary-only requires a benchmark result; omit --dry-run")
    if args.estimate and (args.dry_run or args.summary_only):
        p.error("--estimate runs its own pilot and writes no result; omit --dry-run and --summary-only")
    verbose = not (args.quiet or args.summary_only)
    diagnostics = sys.stdout if verbose else sys.stderr

    import importlib.util

    if importlib.util.find_spec("torch") is None:   # the benchmark runs policies and world models with PyTorch
        print('modo-eval needs PyTorch and the training extras: pip install "modo-sim[train]" '
              "(modo-eval list and modo-eval verify work without them)", file=sys.stderr)
        return 2
    import mujoco

    from modo_sim.bench.constants import BENCHMARK_MUJOCO

    if args.strict and mujoco.__version__ != BENCHMARK_MUJOCO:   # issue #379
        print(f"modo-eval --strict: MuJoCo {mujoco.__version__} is installed, but the benchmark's ground truth is "
              f"defined for MuJoCo {BENCHMARK_MUJOCO}. Install it with: pip install \"modo-sim[bench]\" "
              f"(or pip install mujoco=={BENCHMARK_MUJOCO}), or run without --strict for a non-canonical result.",
              file=sys.stderr)
        return 2
    from modo_sim.bench.check import check
    from modo_sim.bench.fidelity import run_benchmark

    if args.env_id == PICK_PLACE:
        return _run_pick_place(args, p)
    if args.protocol == "1.1" and args.velocity not in ("diff", "controller"):
        p.error("--protocol 1.1 (draft) fixes the velocity channel to 'controller'; leave out --velocity")
    if args.env_id is None:
        args.env_id = TRACK_ENV.get(args.track, PUSHT)
    elif args.track in TRACK_ENV and args.env_id != TRACK_ENV[args.track]:
        p.error(f"--track {args.track} is for {TRACK_ENV[args.track]}, not {args.env_id}")
    tracks = tracks_for(args.env_id)
    if args.track not in tracks:
        p.error(f"--track {args.track} is not available for {args.env_id}; choose from {', '.join(tracks)}")
    if args.difficulty and (args.env_id != PUSHT or args.track != "mixed"):
        p.error("--difficulty is defined for the Push-T mixed track only (--track mixed)")
    if args.difficulty and args.seeds:
        p.error("--difficulty chooses the start states; leave out --seeds")
    if args.env_id != PUSHT and args.world_model == "kit":
        p.error("the kit's reference world model is trained on Push-T only; pass a model for this task")
    track = tracks[args.track]
    if track.get("state") and args.world_model == "kit":
        p.error("the kit's reference world model reads frames; a state track needs a state-based model")
    run_env_id = args.env_id
    if args.shift:
        if args.env_id != PUSHT:
            p.error("--shift is available for ModoPushT-v0 only")
        from modo_sim.bench.shift import SHIFTS, register_shift

        run_env_id = register_shift(args.shift)
        if args.workers != 1:
            if verbose:
                print("  (--shift runs in one process: worker processes would not see the shifted task)", flush=True)
            args.workers = 1
        if verbose:
            print(f"  physics shift '{args.shift}': {SHIFTS[args.shift]}", flush=True)
    if verbose:
        print(f"modo-eval: {args.env_id}, track '{args.track}': {track['about']}", flush=True)
        if args.seeds:
            print(f"  (start states set to {args.seeds} by --seeds)", flush=True)
    if args.dry_run:
        return _dry_run(args, track)
    if track["steps"] or args.world_model == "kit":
        kit = download_kit(args.track, args.world_model == "kit", args.kit_dir)
    else:
        kit = None
    wm_spec = str(kit / "world_model" / "wm.pt") if args.world_model == "kit" and kit is not None else args.world_model
    if track.get("state"):
        wm_spec = state_spec(wm_spec)

    if not args.skip_check:
        if verbose:
            print("Checking the world model against the API...", flush=True)
        rep = check(wm_spec, env_id=args.env_id, episodes=2, steps=20)
        for w in rep.get("warnings", []):
            print("  warning:", w, file=diagnostics)
        if not rep.get("ok", False):
            for e in rep.get("errors", []):
                print("  error:", e, file=diagnostics)
            print("The world model failed the API check; fix the errors above (or pass --skip-check).", file=diagnostics)
            return 1

    t0 = time.time()
    policies = [kit / "policies" / f"dp_pusht_state_step{s}.pt" for s in track["steps"]] if kit else []
    bc_policies = []
    if track.get("bc_epochs"):
        from modo_sim.bench.pushu_pool import build_pool

        bc_policies = build_pool(args.pool_dir, verbose=verbose, epochs=track["bc_epochs"], **track.get("pool", {}))
    extra_specs = list(track.get("extra", ()))
    if track.get("gbc_epochs"):
        from modo_sim.bench.goal_pool import build_pool as build_goal_pool

        goal_pool = build_goal_pool(args.pool_dir, verbose=verbose, epochs=track["gbc_epochs"])
        extra_specs += [("gbc", str(path)) for path in goal_pool]
    if track.get("bc_grid"):
        from modo_sim.bench.pusht_bc_pool import build_pool as build_bc_grid

        bc_policies = build_bc_grid(args.pool_dir, verbose=verbose, **track["bc_grid"])
    bench_kwargs = dict(policies=policies, bc_policies=bc_policies, expert_eps=track["expert_eps"],
                        cem_eps=track.get("cem_eps", ()), chase_eps=track.get("chase_eps", ()),
                        extra_specs=extra_specs,
                        seeds=args.seeds or track["seeds"], horizon=track.get("horizon", 150),
                        workers=args.workers, batch=True,
                        velocity=args.velocity, gt_cache=args.gt_cache, protocol=args.protocol,
                        env_id=run_env_id)
    if args.camera is not None:   # issue #465
        cam = json.loads(Path(args.camera).read_text())
        bench_kwargs["camera"] = cam.get("model", cam)
    if args.estimate or args.time_limit is not None:   # issue #479
        from modo_sim.bench.estimate import format_estimate

        est = run_benchmark(wm_spec, **bench_kwargs, verbose=False, estimate=True)["estimate"]
        print(format_estimate(est, args.time_limit), file=sys.stdout if args.estimate else diagnostics, flush=True)
        if args.estimate:
            return 3 if est.over(args.time_limit) else 0
    if args.ood_data is not None:   # issue #472; not passed otherwise, so results without it are unchanged
        bench_kwargs["ood_data"] = args.ood_data
    if args.difficulty:   # issue #437; the level's start states replace the track's first N
        from modo_sim.bench.difficulty import difficulty_seeds

        bench_kwargs["seed_list"] = difficulty_seeds(args.difficulty)
        bench_kwargs.pop("seeds", None)
    result = run_benchmark(wm_spec, **bench_kwargs, verbose=verbose)
    result["summary"]["track"] = args.track
    if args.difficulty:
        result["summary"]["difficulty"] = args.difficulty
    if args.shift:
        result["summary"]["shift"] = args.shift
    from modo_sim.bench.constants import canonical_reasons

    reasons = canonical_reasons(mujoco.__version__, args.protocol, args.shift, args.velocity)
    if args.difficulty:
        reasons.append(f"difficulty subset ({args.difficulty})")
    result["summary"]["canonical"] = not reasons     # issue #379: comparable with the leaderboard
    if reasons:
        result["summary"]["canonical_reasons"] = reasons
    if args.bias:
        from modo_sim.bench.metrics import policy_bias

        result["summary"]["bias"] = policy_bias(result["policies"])
    if args.verdict == "ever":   # issue #238: own key; summary["verdicts"] is unchanged
        from modo_sim.bench.verdicts import verdicts_by

        result["summary"]["verdicts_ever"] = verdicts_by(result["policies"], "ever")
    args.out.write_text(json.dumps(result, indent=2))
    if args.summary_only:
        print(_summary_json(result))
        return 0

    print(f"\nDone in {time.time() - t0:.0f} s. Result: {args.out}\n")
    print("\n".join(verdict(result)))
    if result["summary"].get("ood"):
        print("\n".join(ood_lines(result["summary"]["ood"])))
    if reasons:
        print("Not a canonical result (not comparable with the leaderboard): " + "; ".join(reasons) + ".")
    if args.bias:   # opt-in per-policy bias test (issue #247)
        from modo_sim.bench.metrics import bias_lines

        print("\n".join(bias_lines(result["summary"].get("bias"))))
    if args.verdict == "ever" and result["summary"].get("verdicts_ever"):
        ve, vf = result["summary"]["verdicts_ever"], result["summary"].get("verdicts") or {}
        print(f"Success-ever verdicts (coverage reached 0.95 at any step): kappa {_k(ve.get('kappa'))}, "
              f"against {_k(vf.get('kappa'))} for the final-coverage verdict.")
    if args.protocol == "1.1":
        print("\nProtocol 1.1 is a DRAFT (docs/benchmark/protocol-1.1.md); its results are not leaderboard entries.")
    elif args.difficulty:
        print(f"\nThe {args.difficulty} difficulty subset is not a leaderboard track; compare it with the same subset "
              "for other models (docs/benchmark/difficulty.md).")
    elif args.shift:
        print(f"\nShifted physics ({args.shift}) is not a leaderboard track; compare it with the same track without --shift.")
    elif args.env_id != PUSHT:
        print(f"\n{args.env_id} tracks are not leaderboard tracks; share the result JSON in an issue if you like.")
    elif track.get("state"):
        print(f"\nThe {args.track} track is [EXPERIMENTAL] and not a leaderboard track.")
    elif args.track in ("quick", "heldout", "mixed-large"):
        print(f"\nThe {args.track} track is not a leaderboard track. For a leaderboard entry run --track mixed (or gpu).")
    else:
        print(f"\nSubmit it to the leaderboard (fields already filled in):\n  {submit_link(result)}")
    return 0


def _summary_json(result: dict) -> str:
    """A tied ranking can produce NaN. Emit valid JSON without changing the saved result."""
    summary = json.loads(json.dumps(result["summary"]), parse_constant=lambda _: None)
    return json.dumps(summary, allow_nan=False)


def _run_pick_place(args, p: argparse.ArgumentParser) -> int:
    """``--env-id ModoPickPlace-v1``: the pick-and-place fidelity run of ``modo_sim.bench.pick_place_fidelity``.

    Same settings and JSON as ``python -m modo_sim.bench.pick_place_fidelity`` (default pool, 30 start states from
    its first seed, 100 steps), then the same verdict summary as the pushing tracks and the stage table.
    """
    if args.world_model == "kit":
        p.error("the kit's reference world model is trained on Push-T only; pass a pick-and-place model or 'oracle'")
    if args.shift:
        p.error("--shift is available for ModoPushT-v0 only")
    if args.protocol != "1.0" or args.velocity != "diff":
        p.error(f"{PICK_PLACE} is scored under its own protocol (pick_place_v1); --protocol and --velocity do not apply")
    from modo_sim.bench import pick_place_fidelity as ppf

    seeds = args.seeds or PICK_PLACE_SEEDS
    verbose = not (args.quiet or args.summary_only)
    if verbose:
        print(f"modo-eval: {PICK_PLACE}, pick-and-place fidelity ({ppf.PROTOCOL}): the default policy pool, {seeds} start "
              f"states from {ppf.FIRST_SEED}, {PICK_PLACE_HORIZON} steps. Not a leaderboard track.", flush=True)
    if args.dry_run:
        from modo_sim.env.pick_place import benchmark_policies

        names = list(benchmark_policies())
        print(f"Dry run: {len(names)} policies x {seeds} start states")
        for n in names:
            print(f"  {n}")
        return 0
    import torch

    t0 = time.time()
    res = ppf.run(args.world_model, seeds, PICK_PLACE_HORIZON, ppf.FIRST_SEED,
                  "cuda" if torch.cuda.is_available() else "cpu", log=print if verbose else lambda _: None)
    args.out.write_text(json.dumps(res, indent=1))
    if args.summary_only:
        print(_summary_json(res))
        return 0
    print(f"\nDone in {time.time() - t0:.0f} s. Result: {args.out}\n")
    print("\n".join(pick_place_verdict(res)))
    return 0


def pick_place_verdict(result: dict) -> list[str]:
    """Plain-language summary of a pick-and-place result: ranking, episode verdicts and the stage table."""
    s = result["summary"]
    lines = []
    for key in ("success", "progress"):
        m = s[key]
        lines.append(f"{key:8s} Spearman {m['spearman']:.3f}  Kendall {m['kendall_tau_b']:.3f}  MMRV {m['mmrv']:.4f}  "
                     f"mean gap {m['mean_abs_gap']:.3f}")
    v = s.get("verdicts")
    if v and v.get("agreement") is not None:
        k = "undefined" if v["kappa"] is None else f"{v['kappa']:.2f}"
        fp = "n/a" if v["false_pass_rate"] is None else f"{v['false_pass_rate']:.2f}"
        ff = "n/a" if v["false_fail_rate"] is None else f"{v['false_fail_rate']:.2f}"
        lines.append(f"Episode verdicts (pass = success): agree {v['agreement']:.2f} "
                     f"(chance {v['chance_agreement']:.2f}, kappa {k}), false pass {fp}, false fail {ff}, "
                     f"pass-rate bias {v['pass_rate_bias']:+.2f}")
        lines += weak_verdict_warning(v)
    sc = s.get("stage_confusion")
    if sc:
        st = sc["stages"]
        w = max(len(x) for x in st) + 1
        lines.append("Furthest stage reached (rows: physics, columns: imagination):")
        lines.append(" " * (w + 2) + "".join(f"{x:>{w}}" for x in st))
        for name, row in zip(st, sc["all"]["matrix"]):
            lines.append(f"  {name:<{w}}" + "".join(f"{c:>{w}}" for c in row))
        a = sc["all"]["agreement"]
        lines.append(f"Same furthest stage in {a:.2f} of episodes" if a is not None else "No episodes")
    return lines


def _dry_run(args, track: dict) -> int:
    """``--dry-run``: show what a run would do, without downloads or benchmark rollouts."""
    from modo_sim.bench.splits import DEV_FIRST_SEED

    names = track_policies(track)
    seeds = args.seeds or track["seeds"]
    horizon = track.get("horizon", 150)
    if getattr(args, "difficulty", None):   # issue #437
        from modo_sim.bench.difficulty import difficulty_seeds

        chosen = difficulty_seeds(args.difficulty)
        seeds = len(chosen)
        where = f"the {args.difficulty} difficulty subset, {chosen[0]} to {chosen[-1]}"
    else:
        where = f"{DEV_FIRST_SEED} to {DEV_FIRST_SEED + seeds - 1}"
    print(f"Dry run: {len(names)} policies x {seeds} start states ({where}), "
          f"{horizon} steps, protocol {args.protocol}")
    if track.get("experimental"):
        print("  [EXPERIMENTAL] not a leaderboard track")
    print(f"Cost: {track_cost(track, seeds)} episode steps in physics and as many in the world model "
          f"({track_cost(track, seeds) / track_cost(TRACKS['mixed']):.1f} times the mixed track)")
    for n in names:
        print(f"  {n}")
    if track["steps"]:
        print(f"  (Diffusion Policy checkpoints come from the Fidelity Kit, {KIT_REPO}; not downloaded in a dry run)")
    if args.skip_check or args.world_model == "kit":
        print("Time estimate: skipped (" + ("--skip-check" if args.skip_check else "the kit model is not downloaded")
              + " in a dry run)")
        return 0
    from modo_sim.bench.check import check

    spec = state_spec(args.world_model) if track.get("state") else args.world_model
    rep = check(spec, env_id=args.env_id, episodes=1, steps=10, track_policies=len(names),
                track_seeds=seeds, horizon=horizon)
    if not rep.get("ok", False):
        for e in rep.get("errors", []):
            print("  error:", e)
        print("The world model failed the API check.")
        return 1
    print(f"Time estimate: about {rep['estimated_track_minutes_wm_only']:.0f} min of world-model time "
          f"({rep['step_ms']:.2f} ms per step); physics time not included")
    return 0


if __name__ == "__main__":
    sys.exit(main())
