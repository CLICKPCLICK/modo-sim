# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Omnipush loader and leave-one-family-out friction transfer (#410), on a synthetic fixture made in MuJoCo."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from modo_sim.real.omnipush import family_map, load_folder  # noqa: E402

SQUARE = [[-0.04, -0.04], [0.04, -0.04], [0.04, 0.04], [-0.04, 0.04]]


def _make(folder, obj, friction, n=2):
    import push_noise_floor as pnf

    sim = pnf.PushSim(mass=0.3, friction=friction, footprint=SQUARE)
    t = np.linspace(0, 0.5, 26)
    for k in range(n):
        tip = np.stack([t, -0.046 + 0.03 * t, (k - 0.5) * 0.01 + 0 * t, 0 * t], 1)
        dx, dy, dth = sim.replay([0, 0, 0], tip)
        obj_pose = np.stack([t, dx * t / 0.5, dy * t / 0.5, dth * t / 0.5], 1)
        d = folder / obj
        d.mkdir(parents=True, exist_ok=True)
        (d / f"push_{k}.json").write_text(json.dumps({"tip_pose": tip.tolist(), "object_pose": obj_pose.tolist()}))


@pytest.fixture()
def data(tmp_path):
    for obj, fr in (("a1", 0.2), ("a2", 0.2), ("b1", 0.2)):
        _make(tmp_path / "pushes", obj, fr)
    (tmp_path / "families.json").write_text(json.dumps({"a1": "shape_a", "a2": "shape_a", "b1": "shape_b"}))
    return tmp_path


def test_loader(data):
    eps = load_folder(data / "pushes", family_map(data / "families.json"))
    assert len(eps) == 6 and {e.metadata["family"] for e in eps} == {"shape_a", "shape_b"}
    assert all(e.licence.startswith("CC BY-NC-SA") for e in eps)
    with pytest.raises(FileNotFoundError):
        load_folder(data / "nothing")


def test_transfer_recovers_the_true_friction(data):
    import omnipush_transfer as transfer

    eps = load_folder(data / "pushes", family_map(data / "families.json"))
    errs = transfer.replay_errors(eps, {o: SQUARE for o in ("a1", "a2", "b1")}, 0.3, frictions=(0.1, 0.2, 0.4))
    res = transfer.leave_one_family_out(eps, errs)
    for row in res["families"].values():
        assert row["friction_own_best"] == 0.2 and row["error_cm_own_best"] < 0.05
    with pytest.raises(ValueError, match="footprint"):
        transfer.replay_errors(eps, {}, 0.3)
