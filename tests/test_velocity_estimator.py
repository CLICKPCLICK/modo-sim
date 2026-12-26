# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import modo_sim  # noqa: E402,F401
from fidelity import RandomPolicy, to_delta  # noqa: E402

from modo_sim.neural.velocity import VEL_IDX, LinearVelocityEstimator  # noqa: E402
from modo_sim.neural.world_model import pose_to_state  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402

POSE = [0, 1, 4, 5, 6, 7]


def _rollout(seed, steps=60):
    b = MujocoBackend()
    env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta").unwrapped
    obs, _ = env.reset(seed=seed)
    obs = obs["state"] if isinstance(obs, dict) else obs
    pol = RandomPolicy()
    pol.reset(seed)
    S, D = [obs], []
    for _ in range(steps):
        d = to_delta(pol(S), S[-1][:2], b)
        obs, *_ = env.step(d)
        S.append(obs["state"] if isinstance(obs, dict) else obs)
        D.append(d)
    env.close()
    return np.array(S), np.array(D), b.dt * 10


def test_short_history_falls_back_to_finite_difference():
    est = LinearVelocityEstimator.load()
    S, D, dt = _rollout(0, 3)
    poses = S[:2, POSE]
    np.testing.assert_allclose(est.state(poses, D[:1]), pose_to_state(poses, dt)[-1], atol=1e-6)


def test_learned_velocity_is_closer_to_the_simulator_than_the_finite_difference():
    est = LinearVelocityEstimator.load()
    S, D, dt = _rollout(123)
    P = S[:, POSE]
    diff_err, learned_err = [], []
    for t in range(3, len(S)):
        true = S[t][VEL_IDX]
        diff_err.append(pose_to_state(P[t - 1:t + 1], dt)[-1][VEL_IDX] - true)
        learned_err.append(est.state(P[: t + 1], D[:t])[VEL_IDX] - true)
    diff_rmse = np.sqrt((np.array(diff_err)[:, :2] ** 2).mean())
    learned_rmse = np.sqrt((np.array(learned_err)[:, :2] ** 2).mean())
    assert learned_rmse < 0.5 * diff_rmse


# --- --velocity sg | kalman in the benchmark (issue #135) ---------------------------------------------------

REFERENCE = Path(__file__).resolve().parent / "data" / "velocity_reference.json"


def _small_run(velocity, tmp_path, **kw):
    from modo_sim.bench.fidelity import run_benchmark

    return run_benchmark("oracle", bootstrap=0, velocity=velocity, gt_cache=tmp_path, **kw)


def test_diff_and_learned_match_the_stored_reference(tmp_path):
    import json

    # The closed-loop rollouts behind the reference change in the last digits with the numpy build (numpy 2.2 on
    # CI's Python 3.10 moves the learned-velocity value by 0.03), so, like the golden physics, the reference holds
    # for the numpy it was made with (checked on 2.4 and 2.5).
    if tuple(int(x) for x in np.__version__.split(".")[:2]) < (2, 4):
        pytest.skip(f"reference made with numpy >= 2.4, this environment has {np.__version__}")
    ref = json.loads(REFERENCE.read_text())
    for vel in ("diff", "learned"):
        r = _small_run(vel, tmp_path, expert_eps=(0.5,), references=False, seeds=2, horizon=30)
        assert r["summary"]["world_model"] == ref[vel]["world_model"]
        got = {p["policy"]: [p["gt_final_coverage"], p["wm_final_coverage"]] for p in r["policies"]}
        assert got == ref[vel]["policies"]


def test_sg_and_kalman_run_end_to_end_with_the_oracle(tmp_path):
    for vel in ("sg", "kalman"):
        r = _small_run(vel, tmp_path, seeds=1, horizon=20)
        assert r["summary"]["world_model"] == f"oracle_physics+{vel}_velocity"
        assert {p["policy"] for p in r["policies"]} == {"random", "hold"}
        for p in r["policies"]:
            assert 0.0 <= p["wm_final_coverage"] <= 1.0


def test_velocity_choices_and_factory():
    import pytest

    from modo_sim.neural.velocity import (
        VELOCITY_CHOICES, KalmanVelocityEstimator, SavitzkyGolayVelocityEstimator, make_velocity_estimator,
    )

    assert VELOCITY_CHOICES == ["diff", "learned", "sg", "kalman", "controller"]
    sg = make_velocity_estimator("sg", 0.02)
    assert isinstance(sg, SavitzkyGolayVelocityEstimator) and (sg.window, sg.order, sg.dt) == (3, 2, 0.02)
    kf = make_velocity_estimator("kalman", 0.02)
    assert isinstance(kf, KalmanVelocityEstimator) and kf.q == 4.0
    with pytest.raises(ValueError):
        make_velocity_estimator("diff", 0.02)


def test_modo_eval_lists_the_new_choices(capsys):
    import pytest

    from modo_sim.cli import main

    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    assert "{diff,learned,sg,kalman,controller}" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        main(["--world-model", "oracle", "--velocity", "bogus"])
    assert e.value.code == 2


def test_controller_estimator_is_exact_without_contact():
    from modo_sim.neural.velocity import ControllerVelocityEstimator, fit_pusher_map

    pm = fit_pusher_map()
    assert pm["check"] < 1e-9
    est = ControllerVelocityEstimator(pm)
    env = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    obs, _ = env.reset(seed=3)
    env.backend.data.qpos[env.backend._qpos_idx["t_x"]] = 5.0  # block out of reach: no contact
    rng = np.random.default_rng(0)
    states, deltas = [obs["state"]], []
    for _ in range(12):
        a = rng.uniform(-0.5, 0.5, 2).astype(np.float32)
        obs, *_ = env.step(a)
        states.append(obs["state"])
        deltas.append(a)
    S = np.array(states)
    poses = S[:, [0, 1, 4, 5, 6, 7]]
    v = est.state(poses, np.array(deltas))[2:4]
    assert np.allclose(v, S[-1, 2:4], atol=1e-4)


def test_controller_map_is_the_same_in_every_push_scene():
    from modo_sim.neural.velocity import fit_pusher_map
    from modo_sim.env import scene_path

    base = fit_pusher_map()
    for env_id in ("ModoPushL-v0", "ModoPushTPosts-v0"):
        pm = fit_pusher_map(scene_path(env_id))
        assert pm["check"] < 1e-9  # contacts are off, so posts or another block shape change nothing
        for k in ("alpha", "beta", "gamma", "delta"):
            assert pm[k] == pytest.approx(base[k], rel=1e-9)
