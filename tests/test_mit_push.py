# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""MIT push loader, repeat spread and the MuJoCo noise-floor comparison (#408), on a synthetic fixture."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from modo_sim.real.mit_push import load_folder, parse_name, relative_final_pose, spread  # noqa: E402


def _write(folder, rep, dx, dy, dth):
    t = np.linspace(0, 0.5, 26)
    tip = np.stack([t, -0.05 + 0.02 * t, 0 * t, 0 * t], 1)            # 1 cm push along +x towards the object
    obj = np.stack([t, 0.0 + dx * t / 0.5, 0.0 + dy * t / 0.5, 0.1 + dth * t / 0.5], 1)
    name = f"motion_surface=abs_shape=rect1_a=0_v=20_i=1.000_s=0.500_t=0.000_rep={rep:04d}.json"
    (folder / name).write_text(json.dumps({"tip_pose": tip.tolist(), "obj_pose": obj.tolist(),
                                            "ft_wrench": [[0, 0, 0, 0], [1, 0, 0, 0]]}))


@pytest.fixture()
def data(tmp_path):
    rng = np.random.default_rng(0)
    for r in range(6):
        _write(tmp_path, r, 0.004 + rng.normal(0, 0.0005), rng.normal(0, 0.0005), rng.normal(0, 0.01))
    return tmp_path


def test_names_and_relative_pose():
    assert parse_name("motion_surface=pu_shape=hex_a=0_v=20_i=2.000_s=0.300_t=0.349")["shape"] == "hex"
    pose = np.array([[0, 1.0, 0.0, np.pi / 2], [1, 1.0, 0.01, np.pi / 2]])
    dx, dy, dth = relative_final_pose(pose)
    assert np.isclose(dx, 0.01) and abs(dy) < 1e-9 and abs(dth) < 1e-9


def test_loader_groups_repeats_and_spread(data):
    eps = load_folder(data)
    assert len(eps) == 6 and len({e.policy_id for e in eps}) == 1 and eps[0].licence.startswith("CC BY-NC-SA")
    s = spread(eps)
    (k, v), = s["nominal_pushes"].items()
    assert v["repeats"] == 6 and 0.05 < v["pos_mm_median"] < 1.5
    assert "surface=abs/shape=rect1" in s["groups"]


def test_refuses_bad_files(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"tip_pose": [[0, 0, 0, 0], [1, 0, 0, 0]]}))
    with pytest.raises(ValueError, match="obj_pose"):
        load_folder(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_folder(tmp_path / "empty")


def test_sim_comparison(data):
    import push_noise_floor as pnf

    res = pnf.run(load_folder(data), pnf.PushSim(), noise_mm=(0.0, 1.0), sim_repeats=4)
    (r,) = res["pushes"].values()
    assert r["sim_nominal_noise_0mm"]["pos_mm_median"] < 1e-6        # MuJoCo is deterministic
    assert r["sim_nominal_noise_1mm"]["repeats"] == 4
