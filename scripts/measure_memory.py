# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Peak memory of the main modo-eval commands (issue #496).

    python scripts/measure_memory.py              # the commands that need no download
    python scripts/measure_memory.py --with-kit   # also the quick track with the kit's world model (downloads it)

Each command runs in its own process; the table gives the peak resident memory of the largest process the command
started (``ru_maxrss`` of the children: with ``--workers 2`` the workers' peaks are not added up) and the wall time.
Linux and macOS only (the ``resource`` module); the numbers depend on the machine and the installed packages.
"""

from __future__ import annotations

import argparse
import platform
import resource
import subprocess
import sys
import tempfile
import time

COMMANDS = [
    ("modo-eval list", ["list"]),
    ("modo-eval doctor --no-render", ["doctor", "--no-render"]),
    ("modo-eval --world-model oracle --track quick --dry-run", ["--world-model", "oracle", "--track", "quick", "--dry-run"]),
    ("modo-eval --world-model oracle --track quick", ["--world-model", "oracle", "--track", "quick", "--skip-check"]),
]
KIT = ("modo-eval --world-model kit --track quick", ["--world-model", "kit", "--track", "quick", "--skip-check"])


def measure(args: list[str], cwd: str) -> tuple[float, float, int]:
    """(peak MB, seconds, exit code) of ``python -m modo_sim.cli ARGS`` in a fresh process."""
    t0 = time.perf_counter()
    script = ("import resource, subprocess, sys; r = subprocess.run([sys.executable, '-c', "
              "'import sys; from modo_sim.cli import main; sys.exit(main(sys.argv[1:]))', *sys.argv[1:]], "
              "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
              "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, r.returncode)")
    out = subprocess.run([sys.executable, "-c", script, *args], cwd=cwd, capture_output=True, text=True, check=True)
    rss, rc = out.stdout.split()
    scale = 1 if platform.system() == "Darwin" else 1024     # bytes on macOS, kilobytes on Linux
    return int(rss) * scale / 2**20, time.perf_counter() - t0, int(rc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--with-kit", action="store_true", help="also run the quick track with the kit's world model")
    a = ap.parse_args(argv)
    if not hasattr(resource, "getrusage"):
        print("needs Linux or macOS")
        return 2
    cmds = COMMANDS + ([KIT] if a.with_kit else [])
    print("| Command | Peak memory | Time | Exit code |")
    print("| --- | --- | --- | --- |")
    with tempfile.TemporaryDirectory() as tmp:
        for label, args in cmds:
            mb, sec, rc = measure(args, tmp)
            print(f"| `{label}` | {mb:.0f} MB | {sec:.0f} s | {rc} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
