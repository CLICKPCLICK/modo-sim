# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Diffusion Policy training for every pushing task: CPU smoke tests (issue #160)."""
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("train_diffusion", ROOT / "training" / "train_diffusion.py")
td = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(td)


def _generate(out: Path, env_id: str, policy: str, n: int, steps: int) -> Path:
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--env-id", env_id,
                        "--policy", policy, "--episodes", str(n), "--first-seed", "0", "--max-steps", str(steps),
                        "--workers", "1", "--out", str(out)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-1500:]
    return out


def _args(tmp_path, steps, **kw):
    a = dict(steps=steps, batch=32, obs_horizon=2, pred_horizon=8, action_horizon=4, dims=[16, 32, 64],
             absolute=False, seed=0, log_every=10_000, ckpt_every=0, device="cpu", save=tmp_path / "dp.pt",
             resume=None)
    a.update(kw)
    return argparse.Namespace(**a)


@pytest.fixture(scope="module")
def pushu_expert(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("pu") / "data", "ModoPushU-v0", "expert", 3, 40)


def test_smoke_training_on_push_u_learns_and_the_checkpoint_acts(pushu_expert, tmp_path):
    from modo_sim.policies.diffusion import load_policy

    eps = td.load_episodes(pushu_expert, only_success=False, env_id="ModoPushU-v0")
    assert len(eps) == 3 and eps[0][0].shape[1] == 11
    args = _args(tmp_path, 300)
    _, ema = td.train(eps, args)
    first, last = np.mean(args.losses[:30]), np.mean(args.losses[-30:])
    assert last < 0.7 * first, (first, last)
    td.save(ema, args, args.save, args.steps)
    pol = load_policy(args.save)
    stats = td.evaluate(pol, 1, 100_000, n_infer=4, env_id="ModoPushU-v0")
    assert 0.0 <= stats["mean_final_coverage"] <= 1.0


def test_training_resumes_from_its_state_file(pushu_expert, tmp_path):
    eps = td.load_episodes(pushu_expert, only_success=False, env_id="ModoPushU-v0")
    state = tmp_path / "train_state.pt"
    a = _args(tmp_path, 40, ckpt_every=20, resume=state)
    td.train(eps, a)
    assert state.exists() and torch.load(state, weights_only=True)["step"] == 40
    b = _args(tmp_path, 60, ckpt_every=20, resume=state)
    td.train(eps, b)
    assert len(b.losses) == 20                                     # only the steps after 40 were run
    assert (tmp_path / "dp_step60.pt").exists()


def test_goal_task_observes_the_target(tmp_path):
    data = _generate(tmp_path / "goal", "ModoPushTGoal-v0", "random", 2, 6)
    eps = td.load_episodes(data, only_success=False, env_id="ModoPushTGoal-v0")
    obs = eps[0][0]
    assert obs.shape[1] == 14
    seed = int(np.load(sorted(data.glob("chunk_*/episode_*.npz"))[0])["seed"])
    np.testing.assert_allclose(obs[0, 11:], td.goal_obs("ModoPushTGoal-v0", seed), atol=1e-6)
    assert td.goal_obs("ModoPushT-v0", 0) is None
