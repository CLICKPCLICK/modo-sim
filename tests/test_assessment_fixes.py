# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the 0.8.1 measurement fixes: pick-place success and termination, tie-safe
metrics and the content-aware training cache."""

import importlib.util
from pathlib import Path
import warnings

import gymnasium as gym
import numpy as np
import pytest

import modo_sim.env  # noqa: F401
from modo_sim.bench.fidelity import kendall_tau_b, mmrv, pairwise_agreement, pearson, spearman
from modo_sim.bench.pick_place_fidelity import ground_truth, imagined_success
from modo_sim.env.pick_place import RELEASE_WIDTH, ModoPickPlaceEnv, PickPlaceExpert, benchmark_policies


class _Counting(ModoPickPlaceEnv):
    """Counts the actions applied, so a test can prove none come after a success."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.calls = 0

    def step(self, action):
        self.calls += 1
        return super().step(action)


@pytest.fixture(scope="module")
def counting_env():
    try:
        return _Counting(obs_mode="rgb_state", width=64, height=64)
    except Exception as e:  # no OpenGL on this machine
        pytest.skip(f"rendering unavailable: {e}")


def test_ground_truth_stops_at_first_success(counting_env) -> None:
    gt = ground_truth(lambda s: PickPlaceExpert(0.0, seed=s), 3, 250, 2, counting_env)
    assert gt["success"] and gt["first_success"] is not None
    assert counting_env.calls == gt["steps"] == gt["first_success"]


@pytest.mark.parametrize("name", ["hold", "random", "push_only"])
def test_non_placing_policies_never_succeed(counting_env, name) -> None:
    pool = benchmark_policies()
    for s in range(3):
        gt = ground_truth(pool[name], 900 + s, 100, 2, counting_env)
        assert not gt["success"]


def test_v1_success_needs_open_fingers() -> None:
    env = gym.make("ModoPickPlace-v1").unwrapped
    obs, _ = env.reset(seed=4)
    expert = PickPlaceExpert(0.0)
    for _ in range(250):
        obs, _, done, _, info = env.step(expert(obs["state"]))
        if done:
            break
    assert info["is_success"] and obs["state"][3] >= RELEASE_WIDTH


def test_imagined_rule_matches_physics_on_true_states() -> None:
    """Applied to true states, the imagined success rule agrees with the environment's own success."""
    env = gym.make("ModoPickPlace-v1").unwrapped
    agree = 0
    for s in range(10):
        obs, _ = env.reset(seed=700 + s)
        pol, prev, t_env, t_rule = PickPlaceExpert(0.0, seed=s), obs["state"], None, None
        for t in range(100):
            obs, _, done, _, _ = env.step(pol(obs["state"]))
            if t_rule is None and imagined_success(obs["state"], prev):
                t_rule = t
            prev = obs["state"]
            if done:
                t_env = t
                break
        agree += (t_env is None) == (t_rule is None)
    assert agree >= 9


def test_imagined_rule_rejects_a_held_cube() -> None:
    state = np.zeros(13, np.float32)
    state[4:7] = [0.1, 0.1, 0.05]
    state[11:13] = [0.1, 0.1]
    state[3] = 0.02  # fingers closed on the cube
    assert not imagined_success(state, state)
    state[3] = 0.04
    assert imagined_success(state, state)


def test_kendall_matches_scipy_with_ties() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, y = rng.integers(0, 4, 8).astype(float), rng.integers(0, 4, 8).astype(float)
        ours, ref = kendall_tau_b(x, y), scipy_stats.kendalltau(x, y).statistic
        assert (np.isnan(ours) and np.isnan(ref)) or ours == pytest.approx(ref)


def test_constant_scores_give_nan_without_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(pearson([0.3, 0.3, 0.3], [0.1, 0.5, 0.9]))
        assert np.isnan(spearman([0.3, 0.3, 0.3], [0.1, 0.5, 0.9]))
        assert np.isnan(kendall_tau_b([0.3, 0.3, 0.3], [0.1, 0.5, 0.9]))


def test_mmrv_tie_rule() -> None:
    # true ties never count; a predicted tie between different true scores counts for the worse policy
    assert mmrv([0.5, 0.5], [0.2, 0.9]) == 0.0
    assert mmrv([0.2, 0.9], [0.5, 0.5]) == pytest.approx(0.35)
    assert mmrv([0.1, 0.5, 0.9], [0.1, 0.5, 0.9]) == 0.0


def test_pairwise_agreement_ignores_near_ties() -> None:
    true, pred = [0.10, 0.11, 0.90], [0.11, 0.10, 0.90]
    assert pairwise_agreement(true, pred) == pytest.approx(2 / 3)
    assert pairwise_agreement(true, pred, tol=0.02) == 1.0


def _train_module():
    path = Path(__file__).resolve().parents[1] / "training" / "train_world_model.py"
    spec = importlib.util.spec_from_file_location("train_world_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_episodes(root: Path, n: int, offset: float) -> None:
    for i in range(n):
        p = root / "chunk_000" / f"episode_{i:06d}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        rgb = np.full((4, 64, 64, 3), int(offset * 100) % 255, np.uint8)
        np.savez(p, rgb=rgb, state=np.full((4, 11), offset, np.float32), action=np.zeros((3, 2), np.float32),
                 coverage=np.zeros(3, np.float32), success=np.asarray(False), seed=np.asarray(i))


def test_cache_rebuilds_when_the_data_mixture_changes(tmp_path) -> None:
    pytest.importorskip("torch")
    tw = _train_module()
    rand, expert = tmp_path / "random", tmp_path / "expert"
    _fake_episodes(rand, 6, 0.1)
    _fake_episodes(expert, 6, 0.7)
    cache = tmp_path / "cache_64.npz"
    a = tw.build_cache(rand, 6, 64, cache)
    b = tw.build_cache(rand, 4, 64, cache, expert, 2)  # same total, other mixture
    assert int(b["n_episodes"]) == 6
    assert str(a["manifest"]) != str(b["manifest"])
    assert np.isclose(b["states"][0, 0], 0.7)  # expert episodes come first, so the cache was rebuilt
    c = tw.build_cache(rand, 4, 64, cache, expert, 2)
    assert str(c["manifest"]) == str(b["manifest"])
    assert (tmp_path / "cache_64_manifest.json").exists()


def test_cache_rebuilds_when_a_file_changes_at_the_same_size(tmp_path) -> None:
    pytest.importorskip("torch")
    tw = _train_module()
    rand = tmp_path / "random"
    _fake_episodes(rand, 3, 0.1)
    cache = tmp_path / "cache_64.npz"
    a = tw.build_cache(rand, 3, 64, cache)
    target = rand / "chunk_000" / "episode_000001.npz"
    size = target.stat().st_size
    with np.load(target) as ep:
        data = dict(ep)
    data["state"] = data["state"] + 0.5  # same shape and dtype, so the file keeps its size
    np.savez(target, **data)
    assert target.stat().st_size == size
    b = tw.build_cache(rand, 3, 64, cache)
    assert str(a["manifest"]) != str(b["manifest"])
    assert np.isclose(b["states"][4, 0], 0.6)  # episode 1 starts at frame 4


def test_success_inside_the_context_is_not_imagined() -> None:
    from modo_sim.bench.pick_place_fidelity import success_in_context

    gt = {"first_success": 1, "progress": 1.0, "final_state": np.zeros(13, np.float32)}
    im = success_in_context(gt, context=2)
    assert im["success"] and im["in_context"] and im["first_success"] == 1
    assert success_in_context({**gt, "first_success": 2}, context=2) is None
    assert success_in_context({**gt, "first_success": None}, context=2) is None


def test_pick_place_results_carry_provenance(tmp_path) -> None:
    from modo_sim.bench.pick_place_fidelity import provenance

    ckpt = tmp_path / "wm.pt"
    ckpt.write_bytes(b"weights")
    p = provenance(str(ckpt))
    assert set(p) >= {"modo_version", "git_commit", "command", "world_model_sha256", "metrics_version"}
    assert len(p["world_model_sha256"]) == 64


def _auroc_pairs(score, label) -> float:
    """AUROC by its definition: the share of (positive, negative) pairs ranked right, ties counting one half."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = s[y][:, None], s[~y][None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


def test_auroc_matches_its_pairwise_definition_with_ties() -> None:
    """Runs everywhere (no optional dependency): checks the rank formula against a brute-force pair count."""
    from modo_sim.bench.fidelity import auroc

    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(3, 40))
        score = rng.integers(0, 5, n).astype(float)  # many ties
        label = rng.random(n) < 0.4
        if label.all() or not label.any():
            continue
        assert auroc(score, label) == pytest.approx(_auroc_pairs(score, label), abs=1e-12)
    assert np.isnan(auroc([0.1, 0.2], [True, True]))


def test_auroc_matches_sklearn_with_ties() -> None:
    sk = pytest.importorskip("sklearn.metrics")
    from modo_sim.bench.fidelity import auroc

    rng = np.random.default_rng(1)
    for _ in range(50):
        score = rng.integers(0, 5, 30).astype(float)  # many ties
        label = rng.random(30) < 0.4
        if label.all() or not label.any():
            continue
        assert auroc(score, label) == pytest.approx(sk.roc_auc_score(label, score))


def test_scripts_use_the_shared_metrics() -> None:
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    for name in ("eval_hallucination.py", "cross_data_agreement.py", "policy_uncertainty.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert "argsort(np.argsort" not in src and "argsort().argsort()" not in src, name


def test_imagined_only_drops_starts_solved_in_context() -> None:
    from modo_sim.bench.pick_place_fidelity import imagined_only

    rows = [
        {"policy": "a", "gt_success_per_seed": [1, 1, 0], "wm_success_per_seed": [1, 0, 0],
         "gt_progress_per_seed": [1, 1, 0.2], "wm_progress_per_seed": [1, 0.5, 0.1],
         "success_in_context_per_seed": [True, False, False]},
        {"policy": "b", "gt_success_per_seed": [0, 0, 0], "wm_success_per_seed": [0, 0, 1],
         "gt_progress_per_seed": [0, 0.1, 0], "wm_progress_per_seed": [0.3, 0, 0.9],
         "success_in_context_per_seed": [False, False, False]},
    ]
    out = imagined_only(rows)
    assert out["in_context_fraction"]["a"] == pytest.approx(1 / 3)
    assert out["success"]["starts_used"] == {"a": 2, "b": 3}


def test_results_registry_is_current() -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "build_results_registry.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_leaderboard_tables_match_result_files() -> None:
    """The generated tables in benchmarks/LEADERBOARD.md must equal what the result files give."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "make_leaderboard.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
