# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Do the benchmark's physics scores change with the MuJoCo version?

A fixed setting (3 Fidelity Kit Diffusion Policy checkpoints, 10 start states, 150 steps, matched-action
protocol) is run in physics under several MuJoCo versions. Each version is installed side by side into a cache
folder (``pip install --target``) and run in its own process, so the installed MuJoCo is not touched. The script
prints the final coverage per policy and start state for every version and the largest difference from the
reference version (the build the ``bench`` extra pins).

    python scripts/mujoco_version_check.py --versions 3.2.7 3.3.7 3.10.0 3.17.0 4.0.1 4.2.0 --out versions.json

Versions without a wheel for this Python are reported and skipped.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

POLICY_STEPS = (10000, 50000, 100000)
FIRST_SEED, SEEDS, HORIZON = 200_000, 10, 150
REFERENCE = "4.2.0"


def worker(out: Path) -> None:
    """Run the fixed setting with whatever MuJoCo this process imports; write coverage per policy and seed."""
    import pkgutil

    # mujoco/__init__.py calls pkgutil.extend_path, which would also pull pure-Python submodules (for example the
    # renderer) from the MuJoCo installed in site-packages. Keep the package to the version under test only.
    extend = pkgutil.extend_path
    pkgutil.extend_path = lambda path, name: path if name == "mujoco" else extend(path, name)
    import mujoco
    pkgutil.extend_path = extend
    from huggingface_hub import hf_hub_download

    from modo_sim.bench.fidelity import make_policy, run_ground_truth
    from modo_sim.cli import KIT_REPO
    from modo_sim.physics.mujoco_backend import MujocoBackend

    backend = MujocoBackend()
    res = {"mujoco": mujoco.__version__, "paths": list(mujoco.__path__), "policies": {}}
    for step in POLICY_STEPS:
        pol = make_policy(("dp", hf_hub_download(KIT_REPO, f"policies/dp_pusht_state_step{step}.pt")))
        cov = []
        for seed in range(FIRST_SEED, FIRST_SEED + SEEDS):
            pol.reset(seed)
            *_, coverage = run_ground_truth(pol, seed, HORIZON, 1, backend=backend)
            cov.append(float(coverage[-1]))
        res["policies"][pol.name] = cov
    out.write_text(json.dumps(res))


def install(version: str, cache: Path) -> Path | None:
    """Install ``mujoco==version`` (and its core package for 4.x) into ``cache/version``; None if it fails."""
    target = cache / version
    pkgs = [f"mujoco=={version}"] + ([f"mujoco-core=={version}"] if version.startswith("4.") else [])
    if all(any(target.glob(f"{p.split('==')[0].replace('-', '_')}-{version}.dist-info")) for p in pkgs):
        return target
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--no-deps", "--target", str(target), *pkgs],
                       capture_output=True, text=True)
    return target if r.returncode == 0 else None


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--versions", nargs="+", default=["3.2.7", "3.3.7", "3.10.0", "3.17.0", "4.0.1", "4.2.0"])
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "modo_mujoco_versions")
    p.add_argument("--out", type=Path, default=Path("mujoco_versions.json"))
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        worker(a.worker)
        return

    results, skipped, paths = {}, {}, {}
    for v in a.versions:
        target = install(v, a.cache)
        if target is None:
            skipped[v] = "no installable wheel for this Python"
            print(f"MuJoCo {v}: skipped ({skipped[v]})", flush=True)
            continue
        tmp = a.cache / f"result_{v}.json"
        env = {**os.environ, "PYTHONPATH": f"{target}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
               "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}
        if tmp.exists() and "paths" in json.loads(tmp.read_text()):  # finished in an earlier, interrupted run
            r = subprocess.CompletedProcess([], 0, "", "")
        else:
            r = subprocess.run([sys.executable, __file__, "--worker", str(tmp)], env=env, capture_output=True,
                               text=True)
        if r.returncode != 0:
            errors = [ln for ln in r.stderr.splitlines() if ln and not ln[0].isspace() and "Error" in ln]
            skipped[v] = (errors[0] if errors else "worker failed")[:200]
            print(f"MuJoCo {v}: skipped ({skipped[v]})", flush=True)
            continue
        res = json.loads(tmp.read_text())
        if res["mujoco"] != v or any(not q.startswith(str(target)) for q in res["paths"]):
            skipped[v] = f"imported {res['mujoco']} instead"
            print(f"MuJoCo {v}: skipped ({skipped[v]})", flush=True)
            continue
        results[v], paths[v] = res["policies"], res["paths"]
        print(f"MuJoCo {v}: done", flush=True)

    ref = REFERENCE if REFERENCE in results else (list(results)[-1] if results else None)
    report = {"setting": {"policies": [f"dp_pusht_state_step{s}" for s in POLICY_STEPS], "first_seed": FIRST_SEED,
                          "seeds": SEEDS, "horizon": HORIZON, "protocol": "matched (v0.1) physics rollouts"},
              "reference": ref, "package_paths": paths, "results": results, "skipped": skipped, "max_abs_diff_from_reference": {}}
    if ref:
        names = list(results[ref])
        print(f"\nfinal coverage per start state (reference MuJoCo {ref})")
        for name in names:
            print(f"\n{name}")
            print("  seed    " + "  ".join(f"{v:>7s}" for v in results))
            for i in range(SEEDS):
                print(f"  {FIRST_SEED + i}  " + "  ".join(f"{results[v][name][i]:7.3f}" for v in results))
            for v in results:
                d = max(abs(x - y) for x, y in zip(results[v][name], results[ref][name]))
                report["max_abs_diff_from_reference"].setdefault(v, {})[name] = d
        print("\nlargest |coverage difference| from the reference, per policy")
        print("  version " + "  ".join(f"{n[-11:]:>11s}" for n in names))
        for v, row in report["max_abs_diff_from_reference"].items():
            print(f"  {v:7s} " + "  ".join(f"{row[n]:11.4f}" for n in names))
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
