# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Language-Table loader and open-loop effector error (#411), on a synthetic fixture with a lagged controller."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from modo_sim.real.language_table import from_steps, load_npz_folder  # noqa: E402


def _episode(rng, T=60):
    a = rng.uniform(-0.01, 0.01, (T, 2))
    ee = np.zeros((T, 2))
    for t in range(1, T):     # the robot follows half of the last action and half of the one before (a lag)
        ee[t] = ee[t - 1] + 0.5 * a[t - 1] + 0.5 * (a[t - 2] if t >= 2 else 0)
    return ee, a


@pytest.fixture()
def shards(tmp_path):
    rng = np.random.default_rng(0)
    for name, n in (("train", 6), ("test", 3)):
        d = tmp_path / name
        d.mkdir()
        for i in range(n):
            ee, a = _episode(rng)
            np.savez(d / f"episode_{i:06d}.npz", effector_translation=ee, action=a)
    return tmp_path


def test_from_steps_and_checks():
    steps = [{"observation": {"effector_translation": [0.1 * k, 0.0]}, "action": [0.1, 0.0]} for k in range(4)]
    ep = from_steps(steps, "e0")
    assert ep.actions.shape == (4, 2) and ep.observations["effector_translation"].shape == (4, 2)
    with pytest.raises(ValueError):
        from_steps(steps[:1], "e1")


def test_model_beats_baselines_on_a_lagged_robot(shards, tmp_path):
    import language_table_open_loop as lt

    out = tmp_path / "r.json"
    assert lt.main(["--train", str(shards / "train"), "--test", str(shards / "test"), "--horizons", "1", "5",
                    "--out", str(out)]) == 0
    import json
    e = json.loads(out.read_text())["errors_mm"]
    assert e["model"]["5"] < e["action"]["5"] and e["model"]["5"] < e["hold"]["5"]
    assert e["model"]["1"] < 0.2 * e["action"]["1"]     # the lag is linear, so the ridge model learns it
    assert len(load_npz_folder(shards / "test")) == 3
