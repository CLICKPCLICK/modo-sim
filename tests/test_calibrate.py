# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-calibrate (issue #409): pushes made in MuJoCo with known friction; the fit must recover it."""

from __future__ import annotations

import json

import numpy as np
import pytest

from modo_sim.real.calibrate import Scene, calibrate, nelder_mead, repeat_spread, split
from modo_sim.real.records import RealEpisode, write_episodes

TRUE = {"sliding": 0.6, "torsional": 1.6}


def _pushes(env_id="ModoPushT-v0", factors=TRUE, n=10, repeats=False):
    scene = Scene(env_id)
    scene.set_factors(factors)
    rng = np.random.default_rng(1)
    eps = []
    for i in range(n):
        tx, ty, yaw = rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.uniform(-np.pi, np.pi)
        ang = rng.uniform(-np.pi, np.pi)
        px, py = tx + 0.14 * np.cos(ang), ty + 0.14 * np.sin(ang)
        d = np.array([tx - px, ty - py]) / 0.14
        off = rng.normal(0, 0.25, 2)   # push a little off centre so the block also turns
        acts = np.tile(np.clip(0.9 * d + off * 0.3, -1, 1), (35, 1)).astype(np.float32)
        final = scene.replay((tx, ty, yaw, px, py), acts)
        eps.append(RealEpisode(episode_id=f"push{i}", source="synthetic", robot="none", task="push", licence="CC0-1.0",
                               citation="test", policy_id="straight", start_state_id=f"s{i // 2 if repeats else i}",
                               start_state={"t_pose": [tx, ty, yaw], "pusher_xy": [px, py]}, actions=acts,
                               final_pose=final.tolist()))
    scene.close()
    return eps


def test_fit_recovers_known_friction():
    res = calibrate(_pushes(), max_evals=80)
    for k, v in TRUE.items():
        assert res["factors"][k] == pytest.approx(v, rel=0.2), res["factors"]
    h = res["error_heldout"]
    assert h["fitted"]["pos_cm_median"] < h["default"]["pos_cm_median"]
    assert h["fitted"]["pos_cm_median"] < 0.3


def test_default_friction_fits_itself_on_another_block():
    res = calibrate(_pushes("ModoPushL-v0", {}, n=6), env_id="ModoPushL-v0", max_evals=40)
    assert res["error_train"]["fitted"]["pos_cm_median"] <= res["error_train"]["default"]["pos_cm_median"] + 1e-6
    assert res["error_train"]["default"]["pos_cm_median"] < 1e-3


def test_cli_writes_report(tmp_path):
    from modo_sim.real.calibrate import main

    write_episodes(tmp_path / "src", _pushes(n=4))
    out = tmp_path / "cal.json"
    assert main(["--source", str(tmp_path / "src"), "--max-evals", "12", "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc["kind"] == "modo_calibration" and set(doc["factors"]) == {"sliding", "torsional"}
    assert "values_fitted" in doc and doc["real_repeat_spread"] is None


def test_repeat_spread_and_split():
    eps = _pushes(factors={}, n=4, repeats=True)
    s = repeat_spread(eps)
    assert s["groups"] == 2 and s["pushes"] == 4
    tr, ho = split(10)
    assert len(ho) == 3 and not set(tr) & set(ho) and split(10) == (tr, ho)


def test_nelder_mead_minimises_a_quadratic():
    x, f, _ = nelder_mead(lambda x: float(((x - [1.0, -2.0]) ** 2).sum()), np.zeros(2), max_evals=300, tol=1e-10)
    assert np.allclose(x, [1, -2], atol=1e-3) and f < 1e-6


def test_unknown_parameter_refused():
    with pytest.raises(ValueError, match="unknown"):
        calibrate(_pushes(n=2), params=["gravity"])
