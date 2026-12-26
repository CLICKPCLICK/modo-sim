# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The copyable adapter conformance file in examples/ passes on a valid model and fails on a broken one."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "examples" / "test_world_model_conformance.py"

BROKEN = '''
import numpy as np
from modo_sim.bench.world_model_api import WorldModelAPI

class BadShape(WorldModelAPI):
    name = "bad_shape"
    context = 2
    def reset(self, frames, actions, states=None):
        return np.zeros((2, 6), np.float32)
    def step(self, action):
        return np.zeros(4, np.float32)   # 4 numbers, not 6
'''


def _run(spec: str, cwd: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "MODO_WM_SPEC": spec, "PYTHONPATH": f"{cwd}{os.pathsep}{ROOT}"}
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(TEMPLATE)],
                          cwd=cwd, env=env, capture_output=True, text=True, timeout=600)


def test_template_passes_on_the_frozen_world(tmp_path):
    r = _run("frozen", tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def test_template_fails_on_a_wrong_pose_shape(tmp_path):
    (tmp_path / "bad_model.py").write_text(BROKEN)
    r = _run("bad_model:BadShape", tmp_path)
    assert r.returncode != 0
    assert "test_loads_and_meets_the_api" in r.stdout
