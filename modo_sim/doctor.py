# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""``modo-eval doctor``: check the installation and say how to fix each problem (issue #478).

Many setup problems (MuJoCo, the rendering backend, missing extras, cache folders) look like benchmark bugs.
This command runs a list of small checks and prints one table row per check: ``ok``, ``warn`` or ``fail``, with a
fix hint for anything that is not ``ok``. It exits 1 if any check fails, else 0.

The checks never use the network: the internet-free check only reads environment variables and the local
Hugging Face cache. Rendering is tried in a separate Python process, so a crash inside the OpenGL driver is
reported as a failed check instead of ending the doctor.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Callable

OK, WARN, FAIL = "ok", "warn", "fail"
MIN_PYTHON = (3, 10)
KIT_REPO = "clickpclick/modo-fidelity-kit"   # same as modo_sim.cli.KIT_REPO (kept here so the doctor imports no torch)
RENDER_TIMEOUT_S = 120

# optional module -> (extra that installs it, what needs it)
OPTIONAL = {
    "torch": ("train", "modo-eval benchmark runs, policies and world models"),
    "huggingface_hub": ("train", "downloading the Fidelity Kit and hf:// world models"),
    "stable_baselines3": ("train", "the PPO policy family and training scripts"),
    "onnx": ("onnx", "scripts/export_onnx.py"),
    "onnxruntime": ("onnx", "checking the ONNX export"),
    "mujoco.mjx": ("mjx", "the [EXPERIMENTAL] MJX backend"),
    "zarr": ("trifinger", "reading the TriFinger RL Datasets (modo_sim.real.trifinger)"),
    "lmdb": ("trifinger", "reading the TriFinger RL Datasets (modo_sim.real.trifinger)"),
    "cv2": ("camera", "the camera model (modo_sim.real.camera, benchmarks/camera_model.py)"),
}


@dataclass
class Check:
    """One row of the doctor's table."""

    name: str
    status: str   # "ok", "warn" or "fail"
    detail: str
    fix: str = ""


def _find_spec(name: str):
    """``importlib.util.find_spec`` that returns None instead of raising for a missing parent package."""
    try:
        return importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None


def _run_python(code: str, timeout: float) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh Python process (the same interpreter) and capture its output."""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)


def _cache_root() -> Path:
    """Where modo-sim keeps its own caches: ``$MODO_CACHE`` or ``~/.cache/modo-sim``."""
    return Path(os.environ.get("MODO_CACHE", Path.home() / ".cache" / "modo-sim"))


def _hf_cache() -> Path:
    """The Hugging Face hub cache, as huggingface_hub resolves it (or its documented default without it)."""
    try:
        from huggingface_hub import constants

        return Path(constants.HF_HUB_CACHE)
    except ImportError:
        if os.environ.get("HF_HUB_CACHE"):
            return Path(os.environ["HF_HUB_CACHE"])
        home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        return Path(home) / "hub"


def _writable(path: Path) -> tuple[bool, str]:
    """Whether files can be created at ``path``, without creating it: test the nearest existing folder."""
    probe = path
    while not probe.exists():
        if probe.parent == probe:
            return False, f"no existing parent folder of {path}"
        probe = probe.parent
    if not probe.is_dir():
        return False, f"{probe} is a file, not a folder"
    try:
        with tempfile.NamedTemporaryFile(dir=probe, prefix=".modo-doctor-"):
            pass
    except OSError as e:
        return False, f"cannot write in {probe}: {e.strerror or e}"
    return True, str(path) + ("" if probe == path else f" (will be created; {probe} is writable)")


def _offline() -> bool:
    return any(os.environ.get(v, "").strip().lower() in ("1", "true", "yes", "on")
               for v in ("MODO_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))


# ------------------------------------------------------------------ checks


def check_python() -> Check:
    text = f"Python {platform.python_version()} ({sys.executable})"
    if tuple(sys.version_info[:2]) < MIN_PYTHON:
        return Check("python", FAIL, text, f"modo-sim needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer.")
    return Check("python", OK, text)


def check_modo_sim() -> Check:
    try:
        import modo_sim
    except Exception as e:   # noqa: BLE001 - any import error is the finding
        return Check("modo-sim", FAIL, f"import failed: {type(e).__name__}: {e}",
                     "Reinstall: pip install --force-reinstall modo-sim (or pip install -e . in a checkout).")
    return Check("modo-sim", OK, f"modo-sim {modo_sim.__version__} at {Path(modo_sim.__file__).parent}")


def check_mujoco() -> Check:
    try:
        import mujoco
    except Exception as e:   # noqa: BLE001
        return Check("mujoco", FAIL, f"import failed: {type(e).__name__}: {e}",
                     'pip install "modo-sim[bench]" (the pinned build) or pip install mujoco')
    from modo_sim.bench.constants import BENCHMARK_MUJOCO

    if mujoco.__version__ != BENCHMARK_MUJOCO:
        return Check("mujoco", WARN, f"MuJoCo {mujoco.__version__}; the benchmark's ground truth is defined for "
                     f"{BENCHMARK_MUJOCO}, so results will be non-canonical",
                     f'pip install "modo-sim[bench]" (or pip install mujoco=={BENCHMARK_MUJOCO}); MuJoCo '
                     f"{BENCHMARK_MUJOCO} needs Python 3.11 or newer.")
    return Check("mujoco", OK, f"MuJoCo {mujoco.__version__} (the benchmark's pinned build)")


def check_physics_step() -> Check:
    try:
        import gymnasium as gym

        import modo_sim  # noqa: F401 - registers the tasks

        env = gym.make("ModoPushT-v0", obs_mode="state")
        try:
            env.reset(seed=0)
            for _ in range(5):
                _, _, _, _, info = env.step(env.action_space.sample())
        finally:
            env.close()
    except Exception as e:   # noqa: BLE001
        return Check("physics step", FAIL, f"ModoPushT-v0 reset/step failed: {type(e).__name__}: {e}",
                     "Reinstall modo-sim and MuJoCo in a fresh virtual environment; if it persists, open an issue "
                     "with the output of modo-eval doctor --json.")
    return Check("physics step", OK, f"ModoPushT-v0: reset and 5 steps (coverage {info['coverage']:.2f})")


_RENDER_CODE = """
import gymnasium as gym, modo_sim, os
env = gym.make("ModoPushT-v0", obs_mode="rgb_state")
obs, _ = env.reset(seed=0)
print(os.environ.get("MUJOCO_GL", ""), obs["rgb"].shape, int(obs["rgb"].max()), sep="|")
env.close()
"""


def _render_fix() -> str:
    if sys.platform.startswith("linux"):
        return ("Headless Linux: install the EGL libraries (sudo apt-get install libegl1 libgl1) or use the CPU "
                "renderer (sudo apt-get install libosmesa6, then export MUJOCO_GL=osmesa). State observations "
                '(obs_mode="state") need no rendering.')
    if sys.platform == "win32":
        return ('On Windows leave MUJOCO_GL unset or set it to glfw ($env:MUJOCO_GL = "glfw"); see docs/windows.md. '
                'State observations (obs_mode="state") need no rendering.')
    return 'Leave MUJOCO_GL unset (or set it to glfw). State observations (obs_mode="state") need no rendering.'


def check_render() -> Check:
    gl = os.environ.get("MUJOCO_GL", "")
    label = f"MUJOCO_GL={gl}" if gl else "MUJOCO_GL unset"
    try:
        r = _run_python(_RENDER_CODE, RENDER_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return Check("rendering", WARN, f"{label}: an rgb_state reset did not finish in {RENDER_TIMEOUT_S} s",
                     _render_fix())
    if r.returncode != 0:
        lines = (r.stderr or r.stdout or "").strip().splitlines()
        last = lines[-1] if lines else f"exit code {r.returncode}"
        return Check("rendering", WARN, f"{label}: rgb_state rendering failed ({last})", _render_fix())
    # "MUJOCO_GL|shape|max pixel": a "|" separator, because MUJOCO_GL is empty when unset (issue #180: the
    # Windows run printed "backend (128," when the line was split on spaces)
    out = r.stdout.strip().splitlines()[-1].split("|") if r.stdout.strip() else ["", "?", "?"]
    backend = out[0] or "default"
    if out[-1].strip() == "0":   # an all-black frame: the context opened but drew nothing
        return Check("rendering", WARN, f"backend {backend}: rgb_state frames are all black", _render_fix())
    return Check("rendering", OK, f"backend {backend}: 128x128 rgb_state frame rendered")


def check_extras() -> list[Check]:
    rows = []
    for module, (extra, need) in OPTIONAL.items():
        if _find_spec(module) is None:
            rows.append(Check(f"extra: {module}", WARN, f"not installed (needed for {need})",
                              f'pip install "modo-sim[{extra}]"'))
        else:
            rows.append(Check(f"extra: {module}", OK, f"installed ({need})"))
    return rows


def check_caches() -> list[Check]:
    folders = [("cache: modo-sim", _cache_root(), "Set MODO_CACHE to a writable folder."),
               ("cache: Hugging Face", _hf_cache(), "Set HF_HOME (or HF_HUB_CACHE) to a writable folder."),
               ("cache: ground truth", Path(".modo_gt_cache").resolve(),
                "Run modo-eval from a writable folder or pass --gt-cache DIR.")]
    rows = []
    for name, path, fix in folders:
        ok, detail = _writable(path)
        rows.append(Check(name, OK, detail) if ok else Check(name, FAIL, detail, fix))
    return rows


def _kit_cached() -> bool | None:
    """Whether the kit's config.json is in the local Hugging Face cache (None: huggingface_hub not installed)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    return isinstance(try_to_load_from_cache(KIT_REPO, "config.json"), str)


def check_offline() -> Check:
    cached = _kit_cached()
    kit = {None: "huggingface_hub not installed", True: "Fidelity Kit in the local cache",
           False: "Fidelity Kit not in the local cache"}[cached]
    if not _offline():
        return Check("internet-free mode", OK, f"off (MODO_OFFLINE and HF_HUB_OFFLINE unset); {kit}")
    if cached is False:
        return Check("internet-free mode", FAIL, "on (MODO_OFFLINE or HF_HUB_OFFLINE set), but the Fidelity Kit is not "
                     "in the local cache",
                     "Download the kit once while online (modo-eval prefetch --track TRACK, or "
                     f"hf download {KIT_REPO}), or pass --kit-dir with a copy of it.")
    return Check("internet-free mode", OK, f"on (MODO_OFFLINE or HF_HUB_OFFLINE set); {kit}")


def run_checks(render: bool = True) -> list[Check]:
    """Run every check in order. A check that raises is reported as a failed row."""
    steps: list[tuple[str, Callable[[], Check | list[Check]]]] = [
        ("python", check_python), ("modo-sim", check_modo_sim), ("mujoco", check_mujoco),
        ("physics step", check_physics_step)]
    if render:
        steps.append(("rendering", check_render))
    steps += [("extras", check_extras), ("caches", check_caches), ("internet-free mode", check_offline)]
    rows: list[Check] = []
    for name, fn in steps:
        try:
            out = fn()
        except Exception as e:   # noqa: BLE001 - one broken check must not hide the others
            out = Check(name, FAIL, f"the check itself raised {type(e).__name__}: {e}",
                        "Please open an issue with this output.")
        rows.extend(out if isinstance(out, list) else [out])
    return rows


def format_table(rows: list[Check]) -> str:
    """The pass/fail table with fix hints under the rows that need them."""
    width = max(len(r.name) for r in rows)
    lines = []
    for r in rows:
        lines.append(f"{r.status.upper():4s}  {r.name:{width}s}  {r.detail}")
        if r.fix and r.status != OK:
            lines.append(f"{'':4s}  {'':{width}s}  fix: {r.fix}")
    n = {s: sum(r.status == s for r in rows) for s in (OK, WARN, FAIL)}
    lines.append(f"\n{n[OK]} ok, {n[WARN]} warnings, {n[FAIL]} failures")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="modo-eval doctor",
                                description="Check the modo-sim installation and print a fix for each problem. "
                                            "Exits 1 if any check fails. Uses no network.")
    p.add_argument("--json", action="store_true", help="Print the checks as JSON instead of a table.")
    p.add_argument("--no-render", action="store_true", help="Skip the rendering check (it starts a Python process).")
    args = p.parse_args(argv)
    rows = run_checks(render=not args.no_render)
    if args.json:
        print(json.dumps([asdict(r) for r in rows], indent=2))
    else:
        print(format_table(rows))
    return 1 if any(r.status == FAIL for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
