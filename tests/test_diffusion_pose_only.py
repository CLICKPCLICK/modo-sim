# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Velocity-free (pose-only) Diffusion Policies (issue #240)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.policies.diffusion import POSE_IDX, load_policy, pose_obs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TINY = ["--steps", "3", "--batch", "16", "--dims", "8", "16", "32", "--pred-horizon", "8", "--action-horizon", "4",
        "--eval-episodes", "1", "--n-infer", "2", "--include-failures"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    from modo_sim.data import collect_episode

    root = tmp_path_factory.mktemp("dp_data")
    for seed in range(3):
        collect_episode(seed, "random", max_steps=30, out_dir=root)
    return root


def _train(data, out, *extra):
    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_diffusion.py"), "--data", str(data),
                        "--save", str(out), *TINY, *extra], capture_output=True, text=True, timeout=900)
    return r


@pytest.fixture(scope="module")
def checkpoints(data, tmp_path_factory):
    d = tmp_path_factory.mktemp("dp")
    pose = _train(data, d / "dp_pose.pt", "--pose-only", "--obs-horizon", "3")
    assert pose.returncode == 0, pose.stdout[-2000:] + pose.stderr[-2000:]
    full = _train(data, d / "dp_full.pt")
    assert full.returncode == 0, full.stdout[-2000:] + full.stderr[-2000:]
    return d / "dp_pose.pt", d / "dp_full.pt"


def test_pose_obs_drops_velocities_and_keeps_a_goal():
    s = np.arange(11, dtype=np.float32)
    np.testing.assert_array_equal(pose_obs(s), [0, 1, 4, 5, 6, 7])
    g = np.concatenate([s, [20, 21, 22]]).astype(np.float32)
    np.testing.assert_array_equal(pose_obs(g), [0, 1, 4, 5, 6, 7, 20, 21, 22])
    assert pose_obs(np.zeros((4, 3, 11))).shape == (4, 3, 6) and POSE_IDX == (0, 1, 4, 5, 6, 7)


def test_training_option_and_default_unchanged(checkpoints):
    pose, full = (load_policy(p) for p in checkpoints)
    assert pose.pose_only and pose.To == 3 and pose.obs_norm.lo.shape[0] == 6
    assert not full.pose_only and full.To == 2 and full.obs_norm.lo.shape[0] == 11   # the default: 11-D, 2 states


def test_pose_only_needs_an_observation_history(data, tmp_path):
    r = _train(data, tmp_path / "x.pt", "--pose-only")
    assert r.returncode != 0 and "--obs-horizon 3" in r.stderr


def test_wrapper_never_reads_velocities(checkpoints):
    from modo_sim.bench.policies import make_policy

    pose_ckpt, full_ckpt = checkpoints
    rng = np.random.default_rng(0)
    hist = [rng.normal(0, 0.05, 11).astype(np.float32) for _ in range(4)]
    for h in hist:
        h[6], h[7] = 1.0, 0.0
    noisy = [h.copy() for h in hist]
    for h in noisy:
        h[[2, 3, 8, 9, 10]] = rng.normal(0, 5, 5)                 # very different velocities, the same poses

    def first_action(ckpt, history):
        pol = make_policy(("dp", str(ckpt)))
        pol.reset(200000)
        return pol(history)

    np.testing.assert_array_equal(first_action(pose_ckpt, hist), first_action(pose_ckpt, noisy))
    assert not np.array_equal(first_action(full_ckpt, hist), first_action(full_ckpt, noisy))   # the default does
