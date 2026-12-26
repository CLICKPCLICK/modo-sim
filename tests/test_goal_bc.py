# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Goal-conditioned behaviour cloning for ModoPushTGoal-v0 (issue #121)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.bench import goal_pool  # noqa: E402
from modo_sim.bench.policies import POLICY_KINDS, STATEFUL_KINDS, make_policy  # noqa: E402
from modo_sim.bench.pushu_pool import train_bc  # noqa: E402


def _fixture_demos(n=40):
    """Tiny demonstrations whose action points from the pusher towards the goal position."""
    rng = np.random.default_rng(200000)
    demos = []
    for k in range(n):
        target = (rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(-np.pi, np.pi))
        S = rng.normal(0, 0.05, (20, 11)).astype(np.float32)
        S[:, 6], S[:, 7] = 1.0, 0.0
        g = goal_pool.goal_features(target)
        A = np.clip((g[:2] - S[:, :2]) * 10, -1, 1).astype(np.float32)
        demos.append({"seed": k, "states": np.concatenate([S, np.repeat(g[None], 20, 0)], 1), "actions": A})
    return demos


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    snaps = train_bc(_fixture_demos(), (30,), seed=0, batch=64)
    p = tmp_path_factory.mktemp("gbc") / "gbc_tiny.pt"
    torch.save({"state_dict": snaps[30], "env_id": goal_pool.ENV_ID, "epochs": 30}, p)
    return p


def test_registered_kind_and_training_on_a_tiny_fixture(ckpt):
    assert "gbc" in POLICY_KINDS and "gbc" in STATEFUL_KINDS
    pol = make_policy(("gbc", str(ckpt)))
    assert isinstance(pol, goal_pool.GoalBCPolicy) and pol.name == "gbc_tiny"


def test_action_depends_on_the_target(ckpt):
    pol = make_policy(("gbc", str(ckpt)))
    s = np.zeros(11, np.float32)
    s[6] = 1.0
    pol.reset(0)
    pol.set_target((0.1, 0.0, 0.0))
    right = pol([s])
    pol.set_target((-0.1, 0.0, 0.0))
    left = pol([s])
    assert right[0] > left[0] + 0.05                    # it pushes towards the goal it is given
    pol.reset(1)
    np.testing.assert_allclose(pol.goal, pol.default_goal)


def test_benchmark_passes_each_episode_target_and_batch_matches_single(ckpt):
    from modo_sim.bench.fidelity import run_benchmark

    kw = dict(env_id="ModoPushTGoal-v0", extra_specs=[("gbc", str(ckpt))], references=False, seeds=2, horizon=6,
              bootstrap=0)
    a, b = run_benchmark("oracle", batch=False, **kw), run_benchmark("oracle", batch=True, **kw)
    for x, y in zip(a["policies"], b["policies"]):
        assert x["gt_final_coverage_per_seed"] == y["gt_final_coverage_per_seed"]
        assert x["wm_final_coverage_per_seed"] == y["wm_final_coverage_per_seed"]


def test_goal_track_in_modo_eval(capsys):
    from modo_sim import cli

    tracks = cli.tracks_for("ModoPushTGoal-v0")
    assert "goal" in tracks and cli.TRACK_ENV["goal"] == "ModoPushTGoal-v0"
    assert cli.main(["--world-model", "oracle", "--track", "goal", "--dry-run", "--skip-check"]) == 0
    out = capsys.readouterr().out
    assert "9 policies x 30 start states" in out and "gbc_epochs200" in out
