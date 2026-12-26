# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Measure environment speed and write a JSON record of the numbers and the machine they came from.

README and docs/overview.md quote steps per second on one CPU core. This script is how those numbers are
made: it warms up, then times several repeats of each mode with a fixed seed and random actions (no policy
cost), and records the median, the spread and everything about the machine that affects them (CPU, cores,
OS, Python, MuJoCo, Modo version and commit). Numbers from different machines are not comparable.

    python benchmarks/perf.py --out perf.json             # state-only, 128x128 RGB, scripted expert
    python benchmarks/perf.py --quick --out perf.json     # a few seconds, for tests

The workflow .github/workflows/perf.yml runs it on a GitHub-hosted runner and uploads the JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import modo_sim  # noqa: E402,F401  # registers the environments


def _cpu_model() -> str:
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def machine() -> dict:
    """Everything about this run's environment that changes the speed."""
    import mujoco

    try:
        from importlib.metadata import version

        modo = version("modo-sim")
    except Exception:  # noqa: BLE001
        modo = "unknown"
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT,
                                timeout=5).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    return {"cpu": _cpu_model(), "logical_cores": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "mujoco": mujoco.__version__, "numpy": np.__version__,
            "modo_version": modo, "git_commit": commit, "mujoco_gl": os.environ.get("MUJOCO_GL", "<unset>"),
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}}


def env_steps_per_second(obs_mode: str, n_steps: int, seed: int = 0, env_id: str = "ModoPushT-v0") -> float:
    env = gym.make(env_id, obs_mode=obs_mode)
    try:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        t0 = time.perf_counter()
        for _ in range(n_steps):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()
        return n_steps / max(time.perf_counter() - t0, 1e-9)
    finally:
        env.close()


def expert_steps_per_second(n_steps: int, seed: int = 0) -> float:
    """Scripted expert in state mode: environment plus planning cost."""
    from modo_sim.experts import PushTExpert

    env = gym.make("ModoPushT-v0", obs_mode="state")
    try:
        obs, _ = env.reset(seed=seed)
        expert = PushTExpert(env.unwrapped.backend)
        t0, done = time.perf_counter(), 0
        while done < n_steps:
            obs, _, terminated, truncated, _ = env.step(expert(obs))
            done += 1
            if terminated or truncated:
                obs, _ = env.reset()
                expert = PushTExpert(env.unwrapped.backend)
        return n_steps / max(time.perf_counter() - t0, 1e-9)
    finally:
        env.close()


def measure(fn, repeats: int, warmup: int) -> dict:
    for _ in range(warmup):
        fn()
    vals = [fn() for _ in range(repeats)]
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals),
            "repeats": repeats, "values": vals}


def run(quick: bool = False, modes: tuple[str, ...] = ("state", "rgb_state", "expert")) -> dict:
    n_state, n_rgb, n_exp, repeats, warmup = (200, 20, 50, 2, 1) if quick else (5000, 300, 1000, 5, 1)
    fns = {"state": lambda: env_steps_per_second("state", n_state),
           "rgb_state": lambda: env_steps_per_second("rgb_state", n_rgb),
           "expert": lambda: expert_steps_per_second(n_exp)}
    steps = {"state": n_state, "rgb_state": n_rgb, "expert": n_exp}
    results = {}
    for m in modes:
        results[m] = measure(fns[m], repeats, warmup) | {"steps_per_repeat": steps[m]}
    return {"description": "Steps per second on one process with random actions (state, rgb_state at the "
                           "default 128x128) and the scripted expert (state mode). Median over repeats after "
                           "a warm-up. Machine-specific.",
            "quick": quick, "machine": machine(), "results": results,
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quick", action="store_true", help="tiny run for tests (numbers are not meaningful)")
    p.add_argument("--modes", nargs="+", default=["state", "rgb_state", "expert"],
                   choices=["state", "rgb_state", "expert"])
    a = p.parse_args(argv)
    res = run(a.quick, tuple(a.modes))
    a.out.write_text(json.dumps(res, indent=1))
    for m, r in res["results"].items():
        print(f"{m:10s} {r['median']:9.1f} steps/s (min {r['min']:.1f}, max {r['max']:.1f}, {r['repeats']} repeats)")
    print(f"machine: {res['machine']['cpu']}, {res['machine']['logical_cores']} logical cores, "
          f"MuJoCo {res['machine']['mujoco']}; wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
