# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Domain-randomised oracle (issue #421) on a tiny pool."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("randomised_oracle", ROOT / "benchmarks" / "randomised_oracle.py")
ro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ro)

INTERVALS = {"point": {"fl_xy": 2.0, "damp_xy": 4.0, "fl_yaw": 0.1, "damp_yaw": 0.04, "mu": 0.3},
             "replicates": [{"fl_xy": 1.0, "damp_xy": 4.0, "fl_yaw": 0.1, "damp_yaw": 0.04, "mu": 0.3},
                            {"fl_xy": 4.0, "damp_xy": 2.0, "fl_yaw": 0.2, "damp_yaw": 0.04, "mu": 0.6}],
             "intervals": {}}


def _joint(model, name, attr):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return float(getattr(model, attr)[model.jnt_dofadr[jid]])


def test_factors_and_scene():
    f = ro.factors_from_intervals(INTERVALS, 50, seed=0, mass_range=(0.8, 1.2))
    assert len(f) == 50 and {d["fl_xy"] for d in f} == {0.5, 2.0}         # replicates over the point estimate
    assert all(0.8 <= d["density"] <= 1.2 for d in f)
    assert ro.factors_from_intervals(INTERVALS, 5, seed=3) == ro.factors_from_intervals(INTERVALS, 5, seed=3)
    no_reps = {"intervals": {"mu": {"point": 0.3, "low": 0.15, "high": 0.6}}}
    assert all(0.5 <= d["mu"] <= 2.0 for d in ro.factors_from_intervals(no_reps, 20))
    m0 = mujoco.MjModel.from_xml_string(ro.scene_xml({}))
    m1 = mujoco.MjModel.from_xml_string(ro.scene_xml({"fl_xy": 2.0, "damp_yaw": 0.5, "mu": 1.5, "density": 1.1}))
    assert _joint(m1, "t_x", "dof_frictionloss") == pytest.approx(2 * _joint(m0, "t_x", "dof_frictionloss"))
    assert _joint(m1, "t_y", "dof_frictionloss") == pytest.approx(2 * _joint(m0, "t_y", "dof_frictionloss"))
    assert _joint(m1, "t_yaw", "dof_damping") == pytest.approx(0.5 * _joint(m0, "t_yaw", "dof_damping"))
    gid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, "t_block_bar")
    assert m1.geom_friction[gid, 0] == pytest.approx(1.5 * m0.geom_friction[gid, 0])
    bid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "t_block")
    assert m1.body_mass[bid] == pytest.approx(1.1 * m0.body_mass[bid])
    with pytest.raises(ValueError, match="none of"):
        ro.factors_from_intervals({"point": {"x": 1.0}, "intervals": {}}, 2)


def test_tiny_pool_report_and_rerun(tmp_path):
    (tmp_path / "iv.json").write_text(json.dumps(INTERVALS))
    args = ["--intervals", str(tmp_path / "iv.json"), "--samples", "2", "--expert-eps", "0", "0.5", "--seeds", "2",
            "--horizon", "12", "--quiet", "--out-dir", str(tmp_path / "out")]
    assert ro.main(args) == 0
    rep = json.loads((tmp_path / "out" / "randomised_oracle.json").read_text())
    assert set(rep["samples"]) == {"0", "1", "2"} and len(rep["policies"]) == 4
    assert rep["samples"]["0"]["physics_vs_base"]["spearman"] == pytest.approx(1.0)
    assert set(rep["verdict_flips"]) == {"1", "2"}
    assert all(0.0 <= f["episode_flip_rate"] <= 1.0 for f in rep["verdict_flips"].values())
    assert all(1 <= lo <= hi <= 4 for lo, hi in rep["rank_range"].values())
    s1 = json.loads((tmp_path / "out" / "sample_1.json").read_text())
    assert s1["summary"]["physics_factors"]["fl_xy"] in (0.5, 2.0)
    s0 = json.loads((tmp_path / "out" / "sample_0.json").read_text())
    assert s0["summary"]["env_id"] == "ModoPushT-v0" and s0["summary"]["physics_factors"] is None
    stamp = (tmp_path / "out" / "sample_2.json").stat().st_mtime_ns
    assert ro.main(args) == 0 and (tmp_path / "out" / "sample_2.json").stat().st_mtime_ns == stamp
    assert np.isfinite(rep["summary"]["spearman_median"])
