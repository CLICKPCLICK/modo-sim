# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check a leaderboard submission: a fidelity result JSON from ``modo-eval`` or ``benchmarks/fidelity.py``.

    python scripts/check_submission.py benchmarks/submissions/my_model.json [...]

A submission passes when it is a well-formed result file (``scripts/validate_results.py`` rules), it scores
exactly the policies and start states of an official Push-T track (``modo_sim.cli.TRACKS``: ``mixed`` or
``gpu``) on the dev start states with Protocol 1.0 and horizon 150, it was run with the benchmark's MuJoCo
version, and its world model is not one of the references (physics oracle, frozen world). The GitHub
workflow ``.github/workflows/submission.yml`` runs this on pull requests that add files under
``benchmarks/submissions/`` and writes the scores to the job summary.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from validate_results import check_fidelity  # noqa: E402

from modo_sim.bench.splits import DEV_FIRST_SEED  # noqa: E402
from modo_sim.cli import TRACKS  # noqa: E402

LEADERBOARD_TRACKS = ("mixed", "gpu")
REFERENCES = ("oracle_physics", "oracle_physics_true_velocity", "oracle_readout", "frozen_world")
BENCHMARK_MUJOCO = "4.2.0"


def track_policies(track: str) -> set[str]:
    t = TRACKS[track]
    return ({f"dp_pusht_state_step{s}" for s in t["steps"]} | {f"expert_eps{e:g}" for e in t["expert_eps"]}
            | {"random", "hold"})


def check(path: Path) -> tuple[list[str], dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if not (isinstance(d, dict) and "policies" in d and "summary" in d):
        return ["not a fidelity result file (needs 'policies' and 'summary')"], {}
    errs = check_fidelity(d)
    s = d["summary"]
    names = {p["policy"] for p in d["policies"]}
    track = next((t for t in LEADERBOARD_TRACKS if names == track_policies(t)), None)
    if track is None:
        errs.append("the policies match no leaderboard track (mixed: 10 policies, gpu: 12); run modo-eval --track mixed")
    elif s.get("seeds") != TRACKS[track]["seeds"]:
        errs.append(f"track {track} uses {TRACKS[track]['seeds']} start states, the file has {s.get('seeds')}")
    if s.get("env_id", "ModoPushT-v0") != "ModoPushT-v0":
        errs.append(f"leaderboard tracks are on ModoPushT-v0, the file is on {s.get('env_id')}")
    if s.get("protocol_version") != "1.0":
        errs.append(f"submissions use Protocol 1.0 (the modo-eval default), the file has {s.get('protocol_version') or s.get('protocol')}")
    if s.get("horizon") != 150:
        errs.append(f"horizon must be 150, the file has {s.get('horizon')}")
    if s.get("first_seed", DEV_FIRST_SEED) != DEV_FIRST_SEED or s.get("split") == "test":
        errs.append(f"submissions use the dev start states from {DEV_FIRST_SEED}; the test start states are locked")
    if s.get("mujoco_version") != BENCHMARK_MUJOCO:
        errs.append(f"run with MuJoCo {BENCHMARK_MUJOCO} (pip install 'modo-sim[bench]'), the file used {s.get('mujoco_version')}")
    if s.get("world_model") in REFERENCES:
        errs.append(f"{s.get('world_model')} is a reference, not a submission")
    row = {"file": Path(path).name, "track": track, "world_model": s.get("world_model"),
           "spearman": s.get("spearman"), "mmrv": s.get("mmrv"), "core_spearman": (s.get("core") or {}).get("spearman"),
           "mean_abs_gap": s.get("mean_abs_gap")}
    return errs, row


def main(paths: list[str]) -> int:
    lines = ["| File | Track | Spearman | Core Spearman | MMRV | Mean gap | Result |", "| --- | --- | --- | --- | --- | --- | --- |"]
    bad = 0
    for p in paths:
        errs, r = check(Path(p))
        f = lambda v, n: "-" if v is None else f"{v:.{n}f}"  # noqa: E731
        lines.append(f"| {Path(p).name} | {r.get('track') or '-'} | {f(r.get('spearman'), 3)} | {f(r.get('core_spearman'), 3)} | "
                     f"{f(r.get('mmrv'), 3)} | {f(r.get('mean_abs_gap'), 3)} | {'pass' if not errs else 'fail'} |")
        for e in errs:
            print(f"{p}: {e}")
        bad += bool(errs)
    table = "\n".join(lines)
    print(table)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write("## Leaderboard submission check\n\n" + table + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
