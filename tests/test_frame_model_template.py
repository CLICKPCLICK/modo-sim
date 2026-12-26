# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The frame-predicting world model template runs through the benchmark (issue #157)."""
from pathlib import Path

import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_template_runs_through_run_benchmark_on_one_start_state(monkeypatch):
    from modo_sim.bench.fidelity import run_benchmark

    monkeypatch.chdir(EXAMPLES)
    r = run_benchmark("frames:frame_model_template:ToyFrameModel", seeds=1, horizon=10, bootstrap=0, batch=True)
    assert r["summary"]["world_model"] == "frames:toy_frame_model"
    assert {p["policy"] for p in r["policies"]} == {"random", "hold"}
    for p in r["policies"]:
        assert 0.0 <= p["wm_final_coverage"] <= 1.0


def test_the_toy_model_moves_the_pusher_and_keeps_the_block(monkeypatch):
    import gymnasium as gym

    import modo_sim  # noqa: F401
    from modo_sim.bench.pose_reader import read_pose

    monkeypatch.syspath_prepend(str(EXAMPLES))
    from frame_model_template import ToyFrameModel

    env = gym.make("ModoPushT-v0", obs_mode="rgb_state")
    obs, _ = env.reset(seed=200003)
    env.close()
    m = ToyFrameModel()
    m.reset(np.stack([obs["rgb"], obs["rgb"]]), np.zeros((1, 2), np.float32))
    before = read_pose(obs["rgb"])
    frame = obs["rgb"]
    for _ in range(3):
        frame = m.step(np.array([1.0, 0.0], np.float32))
    after = read_pose(frame)
    assert 0.04 < after[0] - before[0] < 0.08                 # pusher moved about 6 cm in +x
    np.testing.assert_allclose(after[2:4], before[2:4], atol=0.005)   # block stays
