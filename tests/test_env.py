# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Verification suite for ModoPushT-v0, pose contracts, determinism, and phase-2 hooks."""

from __future__ import annotations

import sys
from pathlib import Path
import warnings

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.env import ModoPushTEnv
from modo_sim.experimental import ConsistencyWorldModel, WorldModelConfig
from modo_sim.render import GaussianSplatRenderer


def test_gymnasium_check_env_rgb_state() -> None:
    """Verify full Gymnasium API compliance with zero warnings for default rgb_state mode."""
    env = gym.make("ModoPushT-v0", render_mode="rgb_array")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env.unwrapped, skip_render_check=False)
        relevant = [
            w for w in caught
            if "check_env" in str(w.filename).lower() or "gymnasium" in str(w.filename).lower()
        ]
        assert not relevant, f"Gymnasium check_env emitted warnings: {[str(w.message) for w in relevant]}"
    finally:
        env.close()


def test_gymnasium_check_env_state_only() -> None:
    """Verify Gymnasium API compliance in headless state-only mode."""
    env = gym.make("ModoPushT-v0", obs_mode="state")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env.unwrapped)
        relevant = [
            w for w in caught
            if "check_env" in str(w.filename).lower() or "gymnasium" in str(w.filename).lower()
        ]
        assert not relevant, f"Gymnasium check_env emitted warnings: {[str(w.message) for w in relevant]}"
    finally:
        env.close()


def test_spaces_and_observation_contract() -> None:
    """Verify RGB and state observation shapes, dtypes, and action space bounds."""
    env = gym.make("ModoPushT-v0")
    try:
        obs, info = env.reset(seed=7)
        assert set(obs.keys()) == {"rgb", "state"}
        assert obs["rgb"].shape == (128, 128, 3)
        assert obs["rgb"].dtype == np.uint8
        assert obs["state"].shape == (11,)
        assert obs["state"].dtype == np.float32
        assert np.all(np.isfinite(obs["state"]))
        assert env.action_space.shape == (2,)
        assert env.action_space.dtype == np.float32
        assert "pos_distance" in info
        assert "object_poses" in info
    finally:
        env.close()


def test_object_poses_contract_and_unit_quaternions() -> None:
    """Verify get_object_poses() returns exact (3,) position and (4,) quaternion per body."""
    env = ModoPushTEnv(obs_mode="state")
    try:
        obs, _ = env.reset(seed=11)
        poses = env.get_object_poses()
        assert set(poses.keys()) == {"pusher", "t_block"}
        for body_name, pose in poses.items():
            pos = pose["position"]
            quat = pose["quaternion"]
            assert isinstance(pos, np.ndarray), f"{body_name} position must be ndarray"
            assert isinstance(quat, np.ndarray), f"{body_name} quaternion must be ndarray"
            assert pos.shape == (3,), f"{body_name} position shape mismatch"
            assert quat.shape == (4,), f"{body_name} quaternion shape mismatch"
            assert np.all(np.isfinite(pos))
            assert np.all(np.isfinite(quat))
            assert np.isclose(np.linalg.norm(quat), 1.0, atol=1e-6)
        assert np.allclose(poses["pusher"]["position"][:2], obs["state"][:2], atol=1e-6)
        assert np.allclose(poses["t_block"]["position"][:2], obs["state"][4:6], atol=1e-6)
    finally:
        env.close()


def test_determinism_under_fixed_seed() -> None:
    """Verify reset(seed) and identical action sequences yield bit-exact trajectories."""
    actions = [np.array([0.4, -0.3], dtype=np.float32) for _ in range(15)]
    actions += [np.array([-0.6, 0.7], dtype=np.float32) for _ in range(15)]

    env_a = gym.make("ModoPushT-v0")
    env_b = gym.make("ModoPushT-v0")
    try:
        obs_a, _ = env_a.reset(seed=1234)
        obs_b, _ = env_b.reset(seed=1234)
        assert np.array_equal(obs_a["state"], obs_b["state"])
        assert np.array_equal(obs_a["rgb"], obs_b["rgb"])

        poses_a = env_a.unwrapped.get_object_poses()
        poses_b = env_b.unwrapped.get_object_poses()
        for body in ("pusher", "t_block"):
            assert np.array_equal(poses_a[body]["position"], poses_b[body]["position"])
            assert np.array_equal(poses_a[body]["quaternion"], poses_b[body]["quaternion"])

        for act in actions:
            step_obs_a, rew_a, term_a, trunc_a, _ = env_a.step(act)
            step_obs_b, rew_b, term_b, trunc_b, _ = env_b.step(act)
            assert np.array_equal(step_obs_a["state"], step_obs_b["state"])
            assert np.array_equal(step_obs_a["rgb"], step_obs_b["rgb"])
            assert rew_a == rew_b
            assert term_a == term_b
            assert trunc_a == trunc_b
    finally:
        env_a.close()
        env_b.close()


def test_pusher_moves_and_reward_is_well_formed() -> None:
    """Verify planar actuator moves the pusher cleanly and reward matches metrics."""
    env = ModoPushTEnv(obs_mode="state")
    try:
        obs0, _ = env.reset(seed=5)
        start_pos = obs0["state"][:2].copy()
        obs1, reward, terminated, truncated, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
        end_pos = obs1["state"][:2]
        assert end_pos[0] > start_pos[0]
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        expected_reward = -info["pos_distance"] + info["orientation_bonus"] + (
            env.goal_bonus if info["is_success"] else 0.0
        )
        assert np.isclose(reward, expected_reward, atol=1e-6)
    finally:
        env.close()


def test_3dgs_neural_and_rpc_hooks() -> None:
    """Verify Phase-2 3DGS renderer, ConsistencyWorldModel, and RPC server contracts."""
    renderer = GaussianSplatRenderer(device="cpu")
    env_3dgs = ModoPushTEnv(render_backend="3dgs", renderer=renderer)
    try:
        poses = env_3dgs.get_object_poses()
        renderer.update_scene(poses)
        frame = renderer.render(poses)
        assert frame.shape == (128, 128, 3) and frame.dtype == np.uint8

        with pytest.raises(ValueError):
            renderer.update_scene({"pusher": {"position": np.zeros(2), "quaternion": np.zeros(4)}})
    finally:
        env_3dgs.close()

    wm = ConsistencyWorldModel(WorldModelConfig(latent_dim=128))
    with pytest.raises(NotImplementedError):
        wm.encode({"state": np.zeros(11, dtype=np.float32)})

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    try:
        from rpc_server import ModoRPCServer
    finally:
        sys.path.pop(0)
    rpc = ModoRPCServer(lambda: ModoPushTEnv(obs_mode="state"))
    try:
        assert rpc.handle_request({"method": "ping"})["status"] == "ready"
        reset_resp = rpc.handle_request({"method": "reset", "params": {"seed": 9}})
        assert reset_resp["ok"] is True
        assert len(reset_resp["obs"]["state"]) == 11
        step_resp = rpc.handle_request({"method": "step", "params": {"action": [0.2, -0.1]}})
        assert step_resp["ok"] is True
        poses_resp = rpc.handle_request({"method": "get_object_poses"})
        assert set(poses_resp["poses"].keys()) == {"pusher", "t_block"}
    finally:
        rpc.handle_request({"method": "close"})


def test_coverage_and_iou_metrics() -> None:
    """Verify coverage/IoU are reported, bounded, and exact at the goal pose."""
    env = ModoPushTEnv(obs_mode="state")
    try:
        _, info = env.reset(seed=3)
        assert 0.0 <= info["coverage"] <= 1.0
        assert 0.0 <= info["iou"] <= info["coverage"] + 1e-9

        b = env.backend
        q = b._qpos_idx
        b.data.qpos[q["t_x"]], b.data.qpos[q["t_y"]], b.data.qpos[q["t_yaw"]] = 0.0, 0.0, 0.0
        coverage, iou = b.coverage_metrics()
        assert np.isclose(coverage, 1.0) and np.isclose(iou, 1.0)

        b.data.qpos[q["t_x"]] = 0.5  # far away: no overlap
        assert b.coverage_metrics() == (0.0, 0.0)
    finally:
        env.close()


def test_episode_limit_and_actuator_tracking() -> None:
    """Verify the 300-step episode limit and that a full action moves the pusher ~action_scale."""
    env = gym.make("ModoPushT-v0", obs_mode="state")
    try:
        assert env.spec.max_episode_steps == 300
        obs, _ = env.reset(seed=0)
        direction = 1.0 if obs["state"][0] < 0 else -1.0
        for _ in range(3):
            prev = obs["state"][0]
            obs, *_ = env.step(np.array([direction, 0.0], dtype=np.float32))
        per_step = abs(obs["state"][0] - prev)
        scale = env.unwrapped.backend.action_scale
        assert 0.8 * scale <= per_step <= 1.2 * scale
    finally:
        env.close()


def test_success_follows_coverage_threshold() -> None:
    """Verify is_success is exactly coverage >= success_coverage."""
    env = ModoPushTEnv(obs_mode="state", success_coverage=0.95)
    try:
        env.reset(seed=1)
        b = env.backend
        q = b._qpos_idx
        b.data.qpos[q["t_x"]], b.data.qpos[q["t_y"]], b.data.qpos[q["t_yaw"]] = 0.0, 0.0, 0.0
        b.data.qpos[q["pusher_x"]], b.data.qpos[q["pusher_y"]] = 0.25, 0.25
        _, terminated, info = env._compute_metrics_and_reward()
        assert info["is_success"] and terminated
        b.data.qpos[q["t_x"]] = 0.01  # 1 cm off: coverage about 0.88, below 0.95
        _, terminated, info = env._compute_metrics_and_reward()
        assert not info["is_success"] and not terminated
        with pytest.raises(ValueError):
            ModoPushTEnv(obs_mode="state", success_coverage=1.5)
    finally:
        env.close()


def test_scripted_expert_solves_seed() -> None:
    """Verify the privileged PushTExpert solves a fixed seed within the episode limit."""
    from modo_sim.experts import PushTExpert

    env = gym.make("ModoPushT-v0", obs_mode="state")
    try:
        obs, info = env.reset(seed=0)
        expert = PushTExpert(env.unwrapped.backend)
        for _ in range(300):
            obs, _, terminated, truncated, info = env.step(expert(obs))
            if terminated or truncated:
                break
        assert info["is_success"]
        assert info["coverage"] >= 0.95
    finally:
        env.close()


def test_block_friction_stops_sliding() -> None:
    """Verify the block stops within a few mm once a gentle push ends (block joint friction)."""
    import mujoco

    env = ModoPushTEnv(obs_mode="state")
    try:
        b = env.backend
        q = b._qpos_idx
        mujoco.mj_resetData(b.model, b.data)
        b.data.qpos[q["pusher_y"]] = -0.16
        b.data.ctrl[:] = [0.0, -0.16]
        mujoco.mj_forward(b.model, b.data)
        for _ in range(8):
            b.step(np.array([0.0, 0.35]))
        y_stop = float(b.data.qpos[q["t_y"]])
        for _ in range(30):
            b.step(np.zeros(2))
        assert abs(float(b.data.qpos[q["t_y"]]) - y_stop) < 0.005
    finally:
        env.close()


def test_make_vec_sync_batches_observations() -> None:
    """Verify modo_sim.make_vec returns batched observations and rewards."""
    envs = modo_sim.make_vec(num_envs=3, vectorization_mode="sync", obs_mode="state")
    try:
        obs, _ = envs.reset(seed=0)
        assert obs["state"].shape == (3, 11)
        obs, reward, terminated, truncated, _ = envs.step(envs.action_space.sample())
        assert obs["state"].shape == (3, 11) and reward.shape == (3,)
    finally:
        envs.close()
    with pytest.raises(ValueError):
        modo_sim.make_vec(num_envs=0)


def test_collect_episode_saves_and_reloads(tmp_path) -> None:
    """Verify a random-interaction episode is saved with consistent shapes and is reproducible."""
    from modo_sim.data import collect_episode, load_episode

    ep, stats = collect_episode(seed=5, policy="random", max_steps=20, out_dir=tmp_path)
    assert stats.path.endswith("chunk_000/episode_000005.npz".replace("/", __import__("os").sep))
    loaded = load_episode(stats.path)
    assert loaded["rgb"].shape == (21, 128, 128, 3) and loaded["rgb"].dtype == np.uint8
    assert loaded["state"].shape == (21, 11) and loaded["action"].shape == (20, 2)
    assert loaded["coverage"].shape == (20,) and int(loaded["seed"]) == 5
    again, _ = collect_episode(seed=5, policy="random", max_steps=20)
    assert np.array_equal(again["action"], ep["action"])


def test_position_mode_matches_delta_mode() -> None:
    """A delta action and its converted position action drive identical physics."""
    env_d = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    env_p = gym.make("ModoPushT-v0", obs_mode="state", action_mode="position").unwrapped
    obs_d, _ = env_d.reset(seed=3)
    obs_p, _ = env_p.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(40):
        a = rng.uniform(-1, 1, size=2).astype(np.float32)
        a_pos = env_d.backend.delta_to_position(obs_d["state"][:2], a)
        obs_d, *_ = env_d.step(a)
        obs_p, *_ = env_p.step(a_pos)
    np.testing.assert_allclose(obs_d["state"], obs_p["state"], atol=1e-5)
    env_d.close()
    env_p.close()


def test_world_model_shapes() -> None:
    """World model v0: encode -> probe -> one dynamics step -> decode keeps shapes."""
    torch = pytest.importorskip("torch")
    from modo_sim.neural.world_model import ModoWorldModel, pose_to_state, to_tensor

    wm = ModoWorldModel().eval()
    frames = np.random.default_rng(0).integers(0, 255, (4, 64, 64, 3), dtype=np.uint8)
    with torch.no_grad():
        z = wm.encoder(to_tensor(frames))
        assert z.shape == (4, 16, 8, 8)
        assert wm.read_pose(z).shape == (4, 6)
        z_next = wm.dynamics(z[None], torch.zeros(1, 4, 2))
        assert z_next.shape == (1, 16, 8, 8)
        assert wm.decoder(z_next).shape == (1, 3, 64, 64)
    poses = np.tile(np.array([0.0, 0.1, 0.05, -0.02, 1.0, 0.0], np.float32), (3, 1))
    assert pose_to_state(poses, 0.02).shape == (3, 11)


def test_fidelity_oracle_tracks_physics() -> None:
    """The physics-oracle world model reproduces MuJoCo; the frozen world does not move the block."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from world_model_api import load_world_model

    from modo_sim.physics.mujoco_backend import MujocoBackend

    env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta").unwrapped
    obs = env.reset(seed=3)[0]["state"]
    states, actions = [obs], []
    rng = np.random.default_rng(0)
    for _ in range(40):  # push towards the block so it actually moves
        a = np.clip((obs[4:6] - obs[0:2]) / 0.02 + rng.normal(0, 0.3, 2), -1, 1).astype(np.float32)
        obs = env.step(a)[0]["state"]
        states.append(obs)
        actions.append(a)
    states, actions = np.array(states), np.array(actions)
    frames = np.zeros((2, 128, 128, 3), np.uint8)
    for spec in ("oracle", "frozen"):
        wm = load_world_model(spec)
        wm.reset(frames, actions[:1], states[:2])
        poses = np.array([wm.step(a) for a in actions[1:]])
        err = np.linalg.norm(poses[-1, 2:4] - states[-1, 4:6])
        moved = np.linalg.norm(states[-1, 4:6] - states[1, 4:6])
        if spec == "oracle":
            assert err < 0.01
        else:
            assert moved > 0.01 and np.allclose(poses[-1, 2:4], states[1, 4:6])
    MujocoBackend().close()


def test_fidelity_matched_protocol_oracle_replay_is_exact() -> None:
    """Fidelity v0.1: physics and imagination execute identical commands, so the oracle replays exactly."""
    import sys
    from pathlib import Path

    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import fidelity
    from world_model_api import load_world_model

    backend = fidelity.MujocoBackend()
    pol = fidelity.RandomPolicy()
    s, f, a, d, c = fidelity.run_ground_truth(pol, 7, 40, 2, matched=True, backend=backend)
    assert np.abs(d).max() <= 1.0 and len(d) == 40
    poses, _ = fidelity.run_imagined(pol, load_world_model("oracle"), s, f, a, 7, 40, backend, replay=True, gt_deltas=d)
    assert np.abs(poses[:, 2:4] - s[: len(poses), 4:6]).max() < 1e-6


def test_push_l_task_registered_and_solvable() -> None:
    """ModoPushL-v0: same API and state layout as Push-T, an L-shaped block, solved by the same expert."""
    from modo_sim.env import scene_path
    from modo_sim.experts import PushTExpert

    env = gym.make("ModoPushL-v0", obs_mode="state")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_env(env.unwrapped, skip_render_check=True)
        backend = env.unwrapped.backend
        boxes = {tuple(np.round(c, 3)) for c, _ in backend.t_boxes}
        assert boxes == {(0.0, 0.066), (-0.068, -0.022)}
        assert backend.spawn_clearance > 0.145
        obs, info = env.reset(seed=0)
        assert obs["state"].shape == (11,)
        expert = PushTExpert(backend)
        for _ in range(300):
            obs, _, terminated, truncated, info = env.step(expert(obs))
            if terminated or truncated:
                break
        assert info["is_success"]
    finally:
        env.close()
    assert scene_path("ModoPushT-v0") is None
    assert str(scene_path("ModoPushL-v0")).endswith("push_l.xml")


def test_push_t_spawn_unchanged() -> None:
    """Adding the L task must not change Push-T episodes (spawn clearance stays 0.145 m)."""
    env = gym.make("ModoPushT-v0", obs_mode="state")
    try:
        assert env.unwrapped.backend.spawn_clearance == pytest.approx(0.145)
    finally:
        env.close()


def test_fidelity_oracle_exact_on_push_l() -> None:
    """The fidelity benchmark runs on the L task, and its physics oracle replays exactly."""
    import sys
    from pathlib import Path

    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import fidelity
    from world_model_api import load_world_model

    from modo_sim.env import scene_path

    backend = fidelity.MujocoBackend(xml_path=scene_path("ModoPushL-v0"))
    pol = fidelity.RandomPolicy()
    s, f, a, d, c = fidelity.run_ground_truth(pol, 7, 40, 2, matched=True, backend=backend, env_id="ModoPushL-v0")
    oracle = load_world_model("oracle", env_id="ModoPushL-v0")
    poses, _ = fidelity.run_imagined(pol, oracle, s, f, a, 7, 40, backend, replay=True, gt_deltas=d)
    assert np.abs(poses[:, 2:4] - s[: len(poses), 4:6]).max() < 1e-6


@pytest.mark.skipif(sys.platform == "win32", reason="the expert's success on these fixed seeds is checked on Linux; MuJoCo contact results differ between platforms and seed 1 fails on Windows")
def test_push_t_posts_task() -> None:
    """ModoPushTPosts-v0: Push-T plus four fixed posts; nothing spawns inside a post, the block can
    hit a post, and the expert solves a seed. Push-T and Push-L start states are unchanged."""
    from modo_sim.env import scene_path
    from modo_sim.experts import PushTExpert

    env = gym.make("ModoPushTPosts-v0", obs_mode="state")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_env(env.unwrapped, skip_render_check=True)
        backend = env.unwrapped.backend
        assert len(backend.obstacle_geom_ids) == 4
        for seed in range(30):
            env.reset(seed=seed)
            assert backend._clear_of_obstacles()
        obstacles = set(backend.obstacle_geom_ids)
        block = set(backend._moving_geom_ids[:2])  # the two boxes of the T
        expert = PushTExpert(backend)
        block_hits = 0
        # Seeds the expert solves on Linux with both MuJoCo 3.x (Python 3.10) and 4.x; a few other seeds
        # flip between versions because contacts with the posts are sensitive to the solver. On macOS and
        # Windows the contacts differ in the last digits (as in test_golden.py), so there the expert must
        # solve at least two of six seeds instead of both Linux seeds (issue #587).
        strict = sys.platform == "linux"
        seeds = (1, 3) if strict else (1, 3, 5, 7, 9, 11)
        solved = []
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            assert obs["state"].shape == (11,)
            expert.reset()
            for _ in range(300):
                obs, _, terminated, truncated, info = env.step(expert(obs))
                pairs = [{c.geom1, c.geom2} for c in backend.data.contact[: backend.data.ncon]]
                block_hits += any(p & obstacles and p & block for p in pairs)
                if terminated or truncated:
                    break
            if strict:
                assert info["is_success"], f"expert failed on seed {seed}"
            if info["is_success"]:
                solved.append(seed)
        assert len(solved) >= 2, f"expert solved only seeds {solved} of {seeds} on {sys.platform}"
        assert block_hits > 0
    finally:
        env.close()
    assert str(scene_path("ModoPushTPosts-v0")).endswith("push_t_posts.xml")
    for env_id in ("ModoPushT-v0", "ModoPushL-v0"):
        e = gym.make(env_id, obs_mode="state")
        try:
            assert e.unwrapped.backend.obstacle_geom_ids == []
            o, _ = e.reset(seed=3)
            assert np.allclose(o["state"][[0, 1, 4, 5]], [0.0839, -0.2254, 0.1224, 0.0492], atol=1e-4)
        finally:
            e.close()


def test_ppo_env_id(tmp_path, monkeypatch) -> None:
    """The training env and both evaluations use the requested task."""
    import sys
    from pathlib import Path
    from unittest.mock import patch

    pytest.importorskip("stable_baselines3")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "training"))
    import train_ppo

    env_id = "ModoPushTPosts-v0"
    monkeypatch.chdir(tmp_path)
    args = ["train_ppo.py", "--env-id", env_id, "--n-envs", "1", "--timesteps", "0", "--eval-episodes", "1"]
    monkeypatch.setattr(sys, "argv", args)
    with patch.object(gym, "make", wraps=gym.make) as make:
        train_ppo.main()
    assert [call.args[0] for call in make.call_args_list] == [env_id] * 3
    assert (tmp_path / "ppo_modo_pushtposts.zip").is_file()


def _blue_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return (b > 150) & (r < 120) & (b - g > 40)


def test_3dgs_renderer_tracks_mujoco() -> None:
    """The 3DGS frame puts the T-block where MuJoCo does, step after step, through gym.make."""
    env_mj = gym.make("ModoPushT-v0", obs_mode="rgb_state")
    env_gs = gym.make("ModoPushT-v0", obs_mode="rgb_state", render_backend="3dgs")
    try:
        o_mj, _ = env_mj.reset(seed=3)
        o_gs, _ = env_gs.reset(seed=3)
        assert o_gs["rgb"].shape == (128, 128, 3) and o_gs["rgb"].dtype == np.uint8
        np.testing.assert_allclose(o_mj["state"], o_gs["state"])
        for _ in range(20):
            a = np.array([0.6, 0.3], np.float32)
            o_mj, *_ = env_mj.step(a)
            o_gs, *_ = env_gs.step(a)
        m1, m2 = _blue_mask(o_mj["rgb"]), _blue_mask(o_gs["rgb"])
        assert m1.sum() > 50 and m2.sum() > 50
        assert (m1 & m2).sum() / (m1 | m2).sum() > 0.6
    finally:
        env_mj.close()
        env_gs.close()


def test_3dgs_covariance_and_ply_roundtrip(tmp_path) -> None:
    """Rigid motion rotates covariances as R Sigma R^T, and a scene survives a .ply round trip."""
    from modo_sim.physics.mujoco_backend import MujocoBackend
    from modo_sim.render.gs_renderer import quat_to_rotmat, read_ply, write_ply

    backend = MujocoBackend()
    backend.reset(seed=0)
    r = GaussianSplatRenderer(backend=backend)
    poses = backend.get_object_poses()
    yaw = 0.7
    q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    moved = {"pusher": poses["pusher"], "t_block": {"position": np.array([0.05, -0.02, 0.02]), "quaternion": q}}
    means, covs = r.world_gaussians(moved)
    sel = r.scene.body == r.scene.body_names.index("t_block")
    R = quat_to_rotmat(q)
    np.testing.assert_allclose(means[sel], r.scene.means[sel] @ R.T + moved["t_block"]["position"], atol=1e-12)
    Rg = quat_to_rotmat(r.scene.quats[sel])
    S = r.scene.scales[sel]
    cov_body = (Rg * S[:, None, :]) @ np.swapaxes(Rg * S[:, None, :], -1, -2)
    np.testing.assert_allclose(covs[sel], R @ cov_body @ R.T, atol=1e-12)

    path = tmp_path / "scene.ply"
    write_ply(r.scene, path)
    back = read_ply(path)
    assert len(back) == len(r.scene) and back.body_names == r.scene.body_names
    np.testing.assert_allclose(back.means, r.scene.means, atol=1e-6)
    np.testing.assert_allclose(back.scales, r.scene.scales, rtol=1e-5)
    np.testing.assert_allclose(back.colors, r.scene.colors, atol=1e-5)
    r2 = GaussianSplatRenderer(scene_path=path, backend=backend)
    assert np.abs(r2.render(poses).astype(int) - r.render(poses).astype(int)).max() <= 2


def test_hallucination_metrics() -> None:
    """Spearman and AUROC helpers of benchmarks/eval_hallucination.py on known cases."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "eval_hallucination.py"
    spec = importlib.util.spec_from_file_location("eval_hallucination", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    x = np.arange(10.0)
    assert mod.spearman(x, x**3) == pytest.approx(1.0)
    assert mod.spearman(x, -x) == pytest.approx(-1.0)
    label = x >= 5
    assert mod.auroc(x, label) == pytest.approx(1.0)
    assert mod.auroc(-x, label) == pytest.approx(0.0)
    assert np.isnan(mod.auroc(x, np.zeros(10, bool)))


def test_dynamics_shift_variants() -> None:
    """Each shifted scene changes only its parameter, and every variant loads in MuJoCo."""
    import importlib.util
    from pathlib import Path

    import mujoco

    from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "dynamics_shift.py"
    spec = importlib.util.spec_from_file_location("dynamics_shift", path)
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    base = DEFAULT_SCENE_PATH.read_text()
    m0 = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    jid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, "t_x")
    for v, check in [("slippery", lambda m: m.dof_frictionloss[m.jnt_dofadr[jid]] / m0.dof_frictionloss[m0.jnt_dofadr[jid]]),
                     ("sticky", lambda m: m.dof_damping[m.jnt_dofadr[jid]] / m0.dof_damping[m0.jnt_dofadr[jid]]),
                     ("heavy", lambda m: m.body_mass.sum() / m0.body_mass.sum())]:
        xml = DEFAULT_SCENE_PATH.parent / f".test_{v}.xml"
        xml.write_text(mod.variant_xml(base, v))
        try:
            m = mujoco.MjModel.from_xml_path(str(xml))
        finally:
            xml.unlink()
        ratio = check(m)
        assert {"slippery": 0.25 < ratio < 0.35, "sticky": 2.9 < ratio < 3.1, "heavy": ratio > 1.2}[v], (v, ratio)
    assert mod.variant_xml(base, "nominal") == base
    assert mod.variant_xml(base, "dim_light") != base


def test_gs_fit_from_images_and_body_frame() -> None:
    """Gaussians fitted to a few 2D views reproduce held-out views, and move with the body."""
    import mujoco

    from modo_sim.physics.mujoco_backend import MujocoBackend
    from modo_sim.render.gs_fit import (FittedGaussians, capture_views, compose_scene, fit_gaussians,
                                         to_body_frame, view_psnr)

    backend = MujocoBackend()
    backend.reset(seed=0)
    m, d = backend.model, backend.data
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "t_block")
    c = d.xpos[bid].copy()
    views = capture_views(m, d, ["t_block"], ["pusher"], c, 0.45, n_azimuth=4, elevations=(-70,), size=32)
    held = capture_views(m, d, ["t_block"], ["pusher"], c, 0.45, n_azimuth=3, elevations=(-50,), size=32)
    blank = FittedGaussians(np.zeros((1, 3)), np.full((1, 3), 1e-3), np.array([[1.0, 0, 0, 0]]), np.ones((1, 3)),
                            np.array([0.01]))
    fg, info = fit_gaussians(views, c - 0.11, c + 0.11, n=300, iters=150, log_every=0)
    assert info["n_kept"] > 50
    assert view_psnr(fg, held) > view_psnr(blank, held) + 3

    # Body frame: placing the body back at its capture pose restores the fitted world Gaussians.
    from modo_sim.render.gs_renderer import GaussianSplatRenderer

    fb = to_body_frame(fg, d.xpos[bid], d.xquat[bid])
    scene = compose_scene({"t_block": fb}, {"t_block": (d.xpos[bid].copy(), d.xquat[bid].copy())},
                          np.ones(3))
    r = GaussianSplatRenderer(backend=backend)
    r.scene = scene
    means, _ = r.world_gaussians({"t_block": {"position": d.xpos[bid].copy(), "quaternion": d.xquat[bid].copy()}})
    np.testing.assert_allclose(means, fg.means, atol=1e-9)


def test_moved_placeholders_warn_from_old_imports() -> None:
    import modo_sim
    import modo_sim.experimental as exp
    import modo_sim.neural as neural

    with pytest.warns(DeprecationWarning):
        assert modo_sim.ConsistencyWorldModel is exp.ConsistencyWorldModel
    with pytest.warns(DeprecationWarning):
        assert neural.WorldModelConfig is exp.WorldModelConfig
    assert "ConsistencyWorldModel" not in modo_sim.__all__


def test_push_u_task_registered_and_solvable() -> None:
    """ModoPushU-v0: three-box U block with the T's area, same API, solved by the same expert."""
    from modo_sim.experts import PushTExpert

    env = gym.make("ModoPushU-v0", obs_mode="state")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_env(env.unwrapped, skip_render_check=True)
        backend = env.unwrapped.backend
        boxes = [tuple(np.round(c, 3)) for c, _ in backend.t_boxes]
        assert boxes == [(0.0, -0.023), (-0.068, 0.032), (0.068, 0.032)]
        assert abs(backend.t_area - 0.013728) < 1e-9  # same area as the T
        obs, info = env.reset(seed=0)
        assert obs["state"].shape == (11,)
        expert = PushTExpert(backend)
        for _ in range(300):
            obs, _, terminated, truncated, info = env.step(expert(obs))
            if terminated or truncated:
                break
        assert info["is_success"]
    finally:
        env.close()


def test_three_box_parsing_leaves_push_t_and_push_l_unchanged() -> None:
    """Push-T and Push-L still have exactly their two boxes (bar, stem) in the same order."""
    for env_id, expected in (("ModoPushT-v0", [(0.0, 0.044), (0.0, -0.044)]),
                             ("ModoPushL-v0", [(0.0, 0.066), (-0.068, -0.022)])):
        env = gym.make(env_id, obs_mode="state")
        assert [tuple(np.round(c, 3)) for c, _ in env.unwrapped.backend.t_boxes] == expected
        env.close()


MODO_TASKS = sorted(env_id for env_id in gym.registry if env_id.startswith("Modo"))


def _state_env(env_id: str) -> gym.Env:
    return gym.make(env_id, obs_mode="state", disable_env_checker=True).unwrapped


@pytest.mark.parametrize("env_id", MODO_TASKS)
def test_out_of_range_actions_act_like_clipped_actions(env_id: str) -> None:
    """Issue #173: in every registered task, an action beyond the bounds gives the same steps as the clipped one."""
    raw_env, clipped_env, inside_env = (_state_env(env_id) for _ in range(3))
    try:
        for env in (raw_env, clipped_env, inside_env):
            env.reset(seed=0)
        box = raw_env.action_space
        signs = np.where(np.arange(box.shape[0]) % 2 == 0, 1.0, -1.0)
        for scale in (1.5, -4.0, 100.0):
            action = (signs * scale).astype(np.float32)
            clipped = np.clip(action, box.low, box.high)
            assert not np.array_equal(action, clipped)
            obs, reward, terminated, truncated, _ = raw_env.step(action)
            expected, expected_reward, expected_terminated, expected_truncated, _ = clipped_env.step(clipped)
            inside, *_ = inside_env.step(0.5 * clipped)
            assert obs.keys() == expected.keys()
            for key in obs:
                np.testing.assert_array_equal(obs[key], expected[key])
            assert (reward, terminated, truncated) == (expected_reward, expected_terminated, expected_truncated)
            # The size of the action matters here, so equal states above are not just an ignored action.
            assert not np.array_equal(obs["state"], inside["state"])
    finally:
        for env in (raw_env, clipped_env, inside_env):
            env.close()


@pytest.mark.parametrize("env_id", MODO_TASKS)
def test_nan_actions_warn_in_mujoco_but_do_not_raise(env_id: str, tmp_path: Path, monkeypatch) -> None:
    """Issue #173, current behaviour: no task rejects NaN. MuJoCo records a warning and the observation stays finite.

    Which warning depends on the task and the MuJoCo version: pick-and-place reports a bad acceleration on 3.x.
    """
    import mujoco

    monkeypatch.chdir(tmp_path)  # MuJoCo writes MUJOCO_LOG.TXT to the working directory
    env = _state_env(env_id)
    try:
        env.reset(seed=0)
        data = env.data if hasattr(env, "data") else env.backend.data
        warn = mujoco.mjtWarning
        kinds = (warn.mjWARN_BADCTRL, warn.mjWARN_BADQPOS, warn.mjWARN_BADQACC)
        assert sum(data.warning[kind].number for kind in kinds) == 0
        obs, *_ = env.step(np.full(env.action_space.shape, np.nan, np.float32))
        assert sum(data.warning[kind].number for kind in kinds) > 0
        for value in obs.values():
            assert np.isfinite(value).all()
    finally:
        env.close()
