# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Golden physics: stored trajectories must repeat to 1e-6 (see scripts/make_golden.py)."""

from pathlib import Path
import importlib.util

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "make_golden", Path(__file__).resolve().parents[1] / "scripts" / "make_golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("task", golden.TASKS)
def test_physics_matches_golden(task):
    stored = np.load(DATA / f"golden_{task}.npz")
    for i, seed in enumerate(stored["seeds"]):
        now = golden.rollout(task, int(seed))
        err = float(np.abs(now - stored["states"][i]).max())
        assert err < 1e-6, (f"{task} seed {seed}: physics changed by {err:.2e} (golden made with MuJoCo "
                            f"{stored['mujoco_version']}); if deliberate, regenerate with scripts/make_golden.py")
