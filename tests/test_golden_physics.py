# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Golden physics: stored trajectories must repeat to 1e-6 (see scripts/make_golden.py)."""

from pathlib import Path
import os
import sys
import importlib.util

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "make_golden", Path(__file__).resolve().parents[1] / "scripts" / "make_golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

DATA = Path(__file__).parent / "data"


@pytest.mark.skipif(sys.platform != "linux", reason="golden physics was recorded on Linux; MuJoCo results differ in the last digits between platforms (2e-5 on macOS, up to 1.4e-2 after 100 contact steps on Windows)")
@pytest.mark.parametrize("task", [pytest.param(t, id=f"{t}-experimental" if t in golden.EXPERIMENTAL else t)
                                  for t in golden.TASKS])
def test_physics_matches_golden(task):
    import mujoco

    stored = np.load(DATA / f"golden_{task}.npz")
    made_with = str(stored["mujoco_version"])
    if mujoco.__version__ != made_with:
        # Contact outcomes differ between MuJoCo builds (3.17.0 vs 4.2.0 moved the block by up to 2 mm in 100
        # steps), so the benchmark's ground truth is defined for one pinned version (modo-sim[bench]).
        msg = f"golden physics made with MuJoCo {made_with}, this environment has {mujoco.__version__}"
        if os.environ.get("MODO_REQUIRE_GOLDEN") == "1":
            # The canonical Linux CI job installs modo-sim[bench]; there a version change must fail, not skip.
            pytest.fail(msg + " (MODO_REQUIRE_GOLDEN=1: install modo-sim[bench])")
        pytest.skip(msg)
    for i, seed in enumerate(stored["seeds"]):
        now = golden.rollout(task, int(seed))
        err = float(np.abs(now - stored["states"][i]).max())
        # The experimental arm's controller solves its inverse kinematics with np.linalg.solve, whose last digits
        # depend on the numpy / LAPACK build (1.8e-5 after 100 steps on CI's Python 3.13), so it gets a looser bound;
        # the benchmark tasks keep 1e-6.
        tol = 1e-4 if task in golden.EXPERIMENTAL else 1e-6
        assert err < tol, (f"{task} seed {seed}: physics changed by {err:.2e} (golden made with MuJoCo "
                            f"{stored['mujoco_version']}); if deliberate, regenerate with scripts/make_golden.py")


def test_benchmark_pin_matches_pyproject():
    import re

    from modo_sim.bench.fidelity import BENCHMARK_MUJOCO

    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert re.search(r'"mujoco==([0-9.]+)"', text).group(1) == BENCHMARK_MUJOCO
    for task in golden.TASKS:
        assert str(np.load(DATA / f"golden_{task}.npz")["mujoco_version"]) == BENCHMARK_MUJOCO


def test_golden_files_are_small():
    for task in golden.TASKS:
        assert (DATA / f"golden_{task}.npz").stat().st_size < 200_000


def test_version_mismatch_fails_when_golden_is_required(monkeypatch):
    import mujoco

    monkeypatch.setattr(mujoco, "__version__", "0.0.0")
    monkeypatch.setenv("MODO_REQUIRE_GOLDEN", "1")
    with pytest.raises(pytest.fail.Exception, match="MODO_REQUIRE_GOLDEN"):
        test_physics_matches_golden(golden.TASKS[0])
    monkeypatch.setenv("MODO_REQUIRE_GOLDEN", "0")
    with pytest.raises(pytest.skip.Exception):
        test_physics_matches_golden(golden.TASKS[0])
