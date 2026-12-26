# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Physical plausibility of imagined rollouts (issue #251): hand-made trajectories and physics rollouts."""
import numpy as np
import pytest

from modo_sim.bench.plausibility import Shapes, Thresholds, footprint_distance, plausibility, plausibility_lines, step_flags

# The Push-T footprint: bar 18 x 4.4 cm centred at y = +4.4 cm, stem 4.4 x 13.2 cm centred at y = -4.4 cm.
T = Shapes(0.022, (((0.0, 0.044), (0.09, 0.022)), ((0.0, -0.044), (0.022, 0.066))))


def pose(px, py, bx=0.0, by=0.0, yaw=0.0):
    return [px, py, bx, by, np.cos(yaw), np.sin(yaw)]


def test_footprint_distance():
    P = np.array([pose(0.0, 0.2), pose(0.0, 0.0), pose(0.2, 0.044), pose(0.0, 0.2, yaw=np.pi)])
    d = footprint_distance(P, T)
    assert d[0] == pytest.approx(0.2 - 0.066)            # above the bar
    assert d[1] < 0                                       # the block centre is inside the stem
    assert d[2] == pytest.approx(0.2 - 0.09)              # right of the bar
    assert d[3] == pytest.approx(0.2 - 0.110)             # turned half a turn: the stem's end now faces up


def test_a_pusher_resting_on_the_block_is_plausible():
    P = np.array([pose(0.0, 0.088 + 0.022 + 0.001 * k) for k in range(10)])   # touching the bar's top edge
    f = step_flags(P, T)
    assert not f["any"].any()


def test_penetration_teleport_and_contactless_motion_are_flagged():
    inside = np.array([pose(0.0, 0.2), pose(0.0, 0.17), pose(0.0, 0.14), pose(0.0, 0.11), pose(0.0, 0.08), pose(0.0, 0.05)])
    assert step_flags(inside, T)["penetration"].tolist() == [False, False, False, False, True]   # 0.8 cm deep is soft contact, 3.8 cm is not
    jump = np.array([pose(0.0, 0.3), pose(0.0, 0.3, 0.05, 0.0)])                    # block jumps 5 cm
    assert step_flags(jump, T)["teleport"].tolist() == [True]
    spin = np.array([pose(0.0, 0.3), pose(0.0, 0.3, yaw=np.radians(30))])
    assert step_flags(spin, T)["teleport"].tolist() == [True]
    fast = np.array([pose(0.0, 0.3), pose(0.06, 0.3)])                              # pusher 6 cm in 20 ms
    assert step_flags(fast, T)["teleport"].tolist() == [True]
    drift = np.array([pose(0.0, 0.3, 0.0, 0.0), pose(0.0, 0.3, 0.01, 0.0)])         # block slides 1 cm alone
    f = step_flags(drift, T)
    assert f["contactless_motion"].tolist() == [True] and not f["teleport"].any()
    pushed = np.array([pose(0.0, 0.09, 0.0, 0.0), pose(0.0, 0.08, 0.0, -0.01)])     # pusher touches, block moves
    assert not step_flags(pushed, T)["contactless_motion"].any()
    assert step_flags(drift, T, Thresholds(still_tol_m=0.02))["contactless_motion"].tolist() == [False]


def test_rates_and_report():
    ok = np.array([pose(0.0, 0.3)] * 11)
    bad = np.array([pose(0.0, 0.3, 0.0, 0.0), pose(0.0, 0.3, 0.01, 0.0)] + [pose(0.0, 0.3, 0.01, 0.0)] * 9)
    nan = np.full((5, 6), np.nan)
    r = plausibility([ok, bad, nan], T)
    assert r["steps"] == 20 and r["episodes"] == 2
    assert r["rates"]["contactless_motion"] == pytest.approx(1 / 20)
    assert r["episodes_with"]["any"] == pytest.approx(0.5)
    assert r["thresholds"]["penetration_tol_m"] == Thresholds().penetration_tol_m
    assert "block moves without contact 0.0500" in "\n".join(plausibility_lines(r))
    assert "not available" in plausibility_lines(None)[0]
    with pytest.raises(ValueError):
        step_flags(np.zeros((1, 6)), T)


def test_shapes_from_backend_match_the_scene():
    from modo_sim.physics.mujoco_backend import MujocoBackend

    sh = Shapes.from_backend(MujocoBackend())
    assert sh.pusher_radius == pytest.approx(0.022)
    assert len(sh.boxes) == 2
    assert np.allclose(np.array(sh.boxes, dtype=float), np.array(T.boxes, dtype=float))


@pytest.mark.parametrize("spec", [("expert", 0.0), ("random",)])
def test_physics_oracle_rollouts_give_near_zero_rates(spec, monkeypatch):
    """Closed-loop imagined rollouts of the physics oracle are physics, so the rates must be (near) zero."""
    from modo_sim.bench.policies import make_policy
    from modo_sim.bench.protocol import run_ground_truth, run_imagined
    from modo_sim.bench.world_model_api import load_world_model
    from modo_sim.physics.mujoco_backend import MujocoBackend

    monkeypatch.setenv("MODO_ALLOW_PRIVILEGED", "1")
    wm, backend, pol = load_world_model("oracle"), MujocoBackend(), make_policy(spec)
    rolls = []
    for seed in (200_000, 200_001):
        s, f, a, d, _ = run_ground_truth(pol, seed, 80, wm.context, True, backend, n_frames=wm.context)
        poses, _ = run_imagined(pol, wm, s, f, a, seed, 80, backend, gt_deltas=d, in_step=True)
        rolls.append(poses)
    r = plausibility(rolls, Shapes.from_backend(backend), start=wm.context - 1)
    assert r["rates"]["any"] <= 0.01, r


def test_script_writes_a_summary(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import plausibility as script

    monkeypatch.setenv("MODO_ALLOW_PRIVILEGED", "1")
    out = tmp_path / "p.json"
    assert script.main(["--world-model", "oracle", "--references", "--seeds", "1", "--horizon", "20",
                        "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert set(res["policies"]) == {"random", "hold"} and res["all"]["steps"] == 2 * 19
    assert res["all"]["rates"]["any"] == 0.0
