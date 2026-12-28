# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Rerun the exact command behind a Fidelity result file and compare it start state by start state.

    modo-eval reproduce RESULT.json                 # the full recorded run
    modo-eval reproduce RESULT.json --seeds 3       # only the first 3 start states (quicker)
    modo-eval reproduce RESULT.json --dry-run       # print the checks and the command, run nothing

Every push-task result file records the command that wrote it (``summary.command``), the modo-sim version and
commit, the MuJoCo and PyTorch versions and, for a checkpoint, the world model's SHA-256. ``reproduce``:

1. compares those versions and hashes with this machine and prints each difference (a different MuJoCo build or
   PyTorch version can change the last digits, enough to flip a contact-rich episode);
2. rebuilds the recorded command for ``modo-eval`` or ``fidelity.py``: the output goes to a new file, the
   physics cache to a new empty folder (so physics is really rerun, not read back), bootstrap intervals and the
   API check are skipped (they do not change any per-start-state value), and ``--seeds N`` keeps the first N
   start states. A checkpoint path from a Hugging Face cache on another machine
   (``.../models--OWNER--REPO/snapshots/REVISION/FILE``) is downloaded again at that exact revision;
3. runs it in a fresh process and compares ``gt_final_coverage_per_seed`` (physics) and
   ``wm_final_coverage_per_seed`` (imagination) of every policy, start state by start state.

Exit code: 0 when every compared value matches (within ``--tol``, default 1e-9), 1 when some differ, 2 when the
file cannot be reproduced (not a push-task result, no recorded command, a missing world model or policy).

Runs that used the locked test start states (``--split test``, from 900000) are not rerun unless
``--log-test-use "<reason>"`` is given; the reason is appended to the test-seed log like any other test use.
Bootstrap intervals (``ci95``) are random resamples and are not compared; ``modo-eval verify`` checks that the
summary agrees with the per-start-state data.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

TOL = 1e-9
HF_CACHE_PATH = re.compile(r"models--([^/\\]+)--([^/\\]+)[/\\]snapshots[/\\]([0-9a-f]{7,64})[/\\](.+)$")
# Options of the two command lines whose value is replaced or dropped when the command is rebuilt.
_REPLACED = {"--out", "--seeds", "--gt-cache", "--bootstrap", "--workers"}
_FLAGS_DROPPED = {"--skip-check", "--dry-run"}
TEST_FIRST_SEED = 900_000


def environment_differences(summary: dict) -> list[str]:
    """Plain-language lines, one per recorded version or hash that differs on this machine (empty: all match)."""
    out: list[str] = []
    try:
        from importlib.metadata import version

        here_modo = version("modo-sim")
    except Exception:
        here_modo = "unknown"
    rec = summary.get("modo_version")
    if rec is not None and rec != here_modo:
        out.append(f"modo-sim: the result was written by {rec}, this machine has {here_modo}")
    from modo_sim.bench.fidelity import _git_commit

    rec, here = summary.get("git_commit"), _git_commit()
    if rec not in (None, "unknown") and here != "unknown" and rec != here:
        out.append(f"commit: the result was written at {rec[:12]}, this checkout is at {here[:12]}")
    try:
        import mujoco

        here_mj = mujoco.__version__
    except ImportError:
        here_mj = "not installed"
    rec = summary.get("mujoco_version")
    if rec is not None and rec != here_mj:
        out.append(f"MuJoCo: the result used {rec}, this machine has {here_mj} (physics can differ in the last "
                   "digits between builds)")
    try:
        import torch

        here_t = str(torch.__version__)
    except ImportError:
        here_t = "not installed"
    rec = summary.get("torch_version")
    if rec is not None and rec != here_t:
        out.append(f"PyTorch: the result used {rec}, this machine has {here_t}")
    return out


def _option_values(argv: list[str], name: str) -> list[str]:
    """The values that follow ``name`` in ``argv`` (up to the next option), or [] when it is absent."""
    if name not in argv:
        return []
    i = argv.index(name) + 1
    vals = []
    while i < len(argv) and not argv[i].startswith("--"):
        vals.append(argv[i])
        i += 1
    return vals


def _strip(argv: list[str], names: set[str], flags: set[str]) -> list[str]:
    """``argv`` without the options in ``names`` (and their values) and the bare flags in ``flags``."""
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        key = a.split("=", 1)[0]
        if key in flags:
            i += 1
        elif key in names:
            i += 1
            if "=" not in a:
                while i < len(argv) and not argv[i].startswith("--"):
                    i += 1
        else:
            out.append(a)
            i += 1
    return out


def program(command: str) -> tuple[str, list[str]]:
    """``("modo-eval" | "fidelity", arguments)`` from a recorded ``summary.command``.

    Raises ValueError for any other program (for example pick-and-place results, which have their own script).
    """
    # summary.command is " ".join(sys.argv), written without quoting, so split it the same way. Windows paths keep
    # their backslashes.
    argv = command.split()
    if not argv:
        raise ValueError("the recorded command is empty")
    head = re.split(r"[/\\]", argv[0])[-1]
    rest = argv[1:]
    if head in ("modo-eval", "modo-eval.exe", "cli.py"):
        if rest[:1] in (["reproduce"], ["verify"], ["list"]):
            raise ValueError(f"the recorded command is 'modo-eval {rest[0]}', not a benchmark run")
        return "modo-eval", rest
    if head == "fidelity.py":
        return "fidelity", rest
    raise ValueError(f"cannot rerun {head!r}: reproduce knows modo-eval and fidelity.py commands")


def localise(path: str) -> str:
    """A local copy of ``path``: the path itself when it exists, else the same file downloaded from the Hugging Face
    Hub at the revision in a cache path such as ``.../models--OWNER--REPO/snapshots/REV/policies/x.pt``."""
    if Path(path).exists():
        return path
    m = HF_CACHE_PATH.search(path)
    if not m:
        raise FileNotFoundError(f"{path} does not exist on this machine")
    from modo_sim.offline import fetch_file   # offline mode (issue #494): cache only, with a clear error

    owner, repo, rev, rel = m.groups()
    return str(fetch_file(f"{owner}/{repo}", rel.replace("\\", "/"), revision=rev))


def uses_test_split(prog: str, args: list[str], summary: dict) -> bool:
    """True when the recorded run opened the locked test start states (from 900000)."""
    if _option_values(args, "--split")[:1] == ["test"]:
        return True
    first = summary.get("first_seed")
    if first is None:
        vals = _option_values(args, "--first-seed")
        first = int(vals[0]) if vals else None
    return first is not None and int(first) >= TEST_FIRST_SEED


def rebuild(summary: dict, out: Path, gt_cache: Path, seeds: int | None, workers: int,
            log_test_use: str | None = None) -> list[str]:
    """The argument list (after the Python interpreter) that reruns the recorded command into ``out``."""
    command = summary.get("command")
    if not command:
        raise ValueError("the result has no summary.command, so the run cannot be rebuilt")
    prog, args = program(command)
    if uses_test_split(prog, args, summary) and not log_test_use:
        raise PermissionError("this result used the locked test start states (from 900000); pass "
                              "--log-test-use \"<reason>\" to rerun it (the use is logged)")
    args = _strip(args, _REPLACED | ({"--log-test-use"} if log_test_use else set()), _FLAGS_DROPPED)
    for opt in ("--world-model", "--policies", "--bc-policies"):
        if opt not in args:
            continue
        i = args.index(opt) + 1
        while i < len(args) and not args[i].startswith("--"):
            special = opt == "--world-model" and (args[i] in ("oracle", "oracle-true-velocity", "oracle-noisy-velocity", "oracle-readout",
                                                              "frozen", "kit") or ":" in args[i].split("/")[-1]
                                                  or args[i].startswith("hf://"))
            if not special:
                args[i] = localise(args[i])
            i += 1
    n = seeds if seeds else int(summary["seeds"])
    args += ["--seeds", str(n), "--out", str(out), "--gt-cache", str(gt_cache), "--workers", str(workers)]
    if log_test_use:
        args += ["--log-test-use", log_test_use]
    if prog == "modo-eval":
        return ["-m", "modo_sim.cli"] + args + ["--skip-check"]
    return ["-m", "modo_sim.bench.fidelity"] + args + ["--bootstrap", "0"]


def compare(stored: dict, fresh: dict, seeds: int, tol: float = TOL) -> tuple[list[str], int]:
    """``(lines, n_different)``: per policy, the largest difference and the start states that differ.

    Only the first ``seeds`` start states of the stored file are compared; a policy missing from either file counts
    as a difference.
    """
    first = int(stored["summary"].get("first_seed", 200_000))
    new = {r["policy"]: r for r in fresh["policies"]}
    lines: list[str] = []
    bad = 0
    for r in stored["policies"]:
        name = r["policy"]
        if name not in new:
            lines.append(f"  {name}: missing from the rerun")
            bad += 1
            continue
        diffs = []
        worst = 0.0
        for side, label in (("gt", "physics"), ("wm", "imagined")):
            a = r.get(f"{side}_final_coverage_per_seed")
            b = new[name].get(f"{side}_final_coverage_per_seed")
            if a is None or b is None:
                diffs.append(f"{label}: no per-start-state values to compare")
                continue
            a, b = a[:seeds], b[:seeds]
            for i, (x, y) in enumerate(zip(a, b)):
                d = abs(float(x) - float(y)) if not (math.isnan(x) and math.isnan(y)) else 0.0
                worst = max(worst, d)
                if d > tol:
                    diffs.append(f"{label} start state {first + i}: stored {x:.6f}, rerun {y:.6f}")
        if diffs:
            bad += 1
            lines.append(f"  {name}: DIFFERENT (largest difference {worst:.2e})")
            lines += [f"      {d}" for d in diffs[:10]]
            if len(diffs) > 10:
                lines.append(f"      ... and {len(diffs) - 10} more")
        else:
            lines.append(f"  {name}: identical")
    extra = sorted(set(new) - {r["policy"] for r in stored["policies"]})
    for name in extra:
        lines.append(f"  {name}: in the rerun but not in the stored file")
        bad += 1
    return lines, bad


def _run(args: list[str]) -> int:
    """Run ``python ARGS`` in a fresh process, echoing its progress lines but not the summary JSON it prints."""
    proc = subprocess.Popen([sys.executable] + args, stdout=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdout is not None
    in_json = False
    for line in proc.stdout:
        in_json = in_json or line.rstrip() == "{"
        if not in_json:
            print(line, end="", flush=True)
    return proc.wait()


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns the exit code (0 identical, 1 different, 2 not reproducible)."""
    p = argparse.ArgumentParser(prog="modo-eval reproduce", description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.splitlines()[5:]))
    p.add_argument("result", type=Path, help="A Fidelity result JSON written by modo-eval or fidelity.py.")
    p.add_argument("--seeds", type=int, default=None, help="Rerun only the first N start states (default: all).")
    p.add_argument("--workers", type=int, default=1, help="Policies evaluated in parallel processes.")
    p.add_argument("--tol", type=float, default=TOL, help="Largest coverage difference counted as identical.")
    p.add_argument("--out", type=Path, default=None, help="Keep the rerun's result JSON here (default: temporary).")
    p.add_argument("--log-test-use", default=None,
                   help="Reason for rerunning a result on the locked test start states (appended to the log).")
    p.add_argument("--dry-run", action="store_true", help="Print the checks and the command, run nothing.")
    a = p.parse_args(argv)

    try:
        stored = json.loads(a.result.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"cannot read {a.result}: {e}")
        return 2
    from modo_sim.bench.verify import skip_reason

    why = skip_reason(stored)
    if why is not None:
        print(f"{a.result} is not a push-task Fidelity result ({why}); reproduce cannot rerun it")
        return 2
    s = stored["summary"]
    if a.seeds is not None and not 1 <= a.seeds <= int(s["seeds"]):
        print(f"--seeds must be between 1 and {s['seeds']} (the start states in the file)")
        return 2
    seeds = a.seeds or int(s["seeds"])

    diffs = environment_differences(s)
    if diffs:
        print("Versions differ from the recorded run, so the last digits may differ:")
        print("\n".join(f"  {d}" for d in diffs))
    else:
        print("Versions match the recorded run (modo-sim, commit, MuJoCo, PyTorch where recorded).")

    with tempfile.TemporaryDirectory(prefix="modo_reproduce_") as tmp:
        out = a.out or Path(tmp) / "rerun.json"
        try:
            args = rebuild(s, out, Path(tmp) / "gt_cache", a.seeds, a.workers, a.log_test_use)
        except (ValueError, PermissionError, FileNotFoundError) as e:
            print(f"cannot reproduce: {e}")
            return 2
        sha = s.get("world_model_sha256")
        wm = _option_values(args, "--world-model")[:1]
        if sha and wm and Path(wm[0]).is_file():
            import hashlib

            here = hashlib.sha256(Path(wm[0]).read_bytes()).hexdigest()
            if here != sha:
                print(f"  world model: the file's SHA-256 is {here[:12]}..., the result recorded {sha[:12]}...")
        print(f"Rerunning {seeds} of {s['seeds']} start states:\n  python " + " ".join(shlex.quote(x) for x in args))
        if a.dry_run:
            return 0
        returncode = _run(args)
        if returncode != 0 or not out.exists():
            print(f"the rerun failed (exit code {returncode})")
            return 2
        fresh = json.loads(out.read_text(encoding="utf-8"))
    lines, bad = compare(stored, fresh, seeds, a.tol)
    print(f"\nPer-policy comparison, {seeds} start states (physics and imagined final coverage):")
    print("\n".join(lines))
    if bad:
        print(f"\nDIFFERENT: {bad} of {len(stored['policies'])} policies differ."
              + (" The versions above differ, which can explain small differences." if diffs else ""))
        return 1
    print(f"\nIDENTICAL: all {len(stored['policies'])} policies match on {seeds} start states.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
