# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Protocol v0.2: the policy continues from its physics episode, and the physics cache is content-keyed."""

import numpy as np
import sys

import pytest

torch = pytest.importorskip("torch")

from modo_sim.bench import fidelity  # noqa: E402
from modo_sim.bench.world_model_api import load_world_model  # noqa: E402

HORIZON = 40


class _BatchedOracle:
    """Several physics oracles (estimated velocities) behind the batched interface."""

    batched, privileged = True, True

    def __init__(self, n):
        self.ms = [load_world_model("oracle") for _ in range(n)]
        self.context = self.ms[0].context

    def reset_batch(self, frames, actions, states=None):
        return np.stack([m.reset(f, a, s) for m, f, a, s in zip(self.ms, frames, actions, states)])

    def step_batch(self, actions):
        return np.stack([m.step(a) for m, a in zip(self.ms, actions)])


def _physics(seeds):
    backend = fidelity.MujocoBackend()
    gts = [fidelity.run_ground_truth(fidelity.RandomPolicy(), s, HORIZON, 2, matched=True, backend=backend)
           for s in seeds]
    return backend, gts


def test_v02_oracle_with_true_velocity_repeats_physics() -> None:
    """With true velocities and the policy kept in step, imagination is the physics episode."""
    seeds = [7, 8]
    backend, gts = _physics(seeds)
    for g, s in zip(gts, seeds):
        p, c = fidelity.run_imagined(fidelity.RandomPolicy(), load_world_model("oracle-true-velocity"), g[0], g[1],
                                     g[2], s, HORIZON, backend, gt_deltas=g[3], in_step=True)
        assert np.abs(p[:, 2:4] - g[0][: len(p), 4:6]).max() < 1e-6
        assert abs(c[-1] - g[4][-1]) < 1e-6


def test_v02_batched_equals_single() -> None:
    """run_imagined_batch keeps policies in step exactly as run_imagined does."""
    seeds = [7, 8]
    backend, gts = _physics(seeds)
    single = [fidelity.run_imagined(fidelity.RandomPolicy(), load_world_model("oracle"), g[0], g[1], g[2], s,
                                    HORIZON, backend, gt_deltas=g[3], in_step=True)[0] for g, s in zip(gts, seeds)]
    batched, _ = fidelity.run_imagined_batch([fidelity.RandomPolicy() for _ in seeds], _BatchedOracle(len(seeds)),
                                             gts, seeds, HORIZON, backend, in_step=True)
    for a, b in zip(single, batched):
        assert np.abs(a - b).max() < 1e-6


def test_v01_restart_changes_the_policy_sequence() -> None:
    """Protocol v0.1 restarts the policy, so the same oracle leaves the physics episode (kept for old results)."""
    seeds = [7, 8]
    backend, gts = _physics(seeds)
    gap = 0.0
    for g, s in zip(gts, seeds):
        p, _ = fidelity.run_imagined(fidelity.RandomPolicy(), load_world_model("oracle-true-velocity"), g[0], g[1],
                                     g[2], s, HORIZON, backend, gt_deltas=g[3], in_step=False)
        gap = max(gap, np.abs(p[:, 0:2] - g[0][: len(p), 0:2]).max())
    assert gap > 1e-3


def test_run_benchmark_rejects_unknown_protocol() -> None:
    with pytest.raises(ValueError):
        fidelity.run_benchmark("oracle", seeds=1, horizon=5, bootstrap=0, protocol="v9")


def test_ground_truth_cache_key_follows_checkpoint_content(tmp_path) -> None:
    """A new checkpoint saved under an old file name must not reuse old physics rollouts."""
    backend = fidelity.MujocoBackend()

    class Named(fidelity.RandomPolicy):
        name = "dp_same_name"

    a, b = Named(), Named()
    a._fingerprint, b._fingerprint = "weights-A", "weights-B"
    fidelity.cached_ground_truth(tmp_path, a, 3, 10, 2, True, backend)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    fidelity.cached_ground_truth(tmp_path, a, 3, 10, 2, True, backend)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    fidelity.cached_ground_truth(tmp_path, b, 3, 10, 2, True, backend)
    assert len(list(tmp_path.glob("*.npz"))) == 2


def test_late_hand_over_with_exact_physics_matches_truth():
    """With a later hand-over the context, the policy history and the scoring stay aligned."""
    from modo_sim.bench.fidelity import run_benchmark

    r = run_benchmark("oracle-true-velocity", expert_eps=[0], references=False, seeds=1, horizon=60,
                      protocol="v0.2", workers=1, bootstrap=0, batch=True, start=30)
    row = r["policies"][0]
    assert r["summary"]["start"] == 30
    assert row["gt_final_coverage_per_seed"] == row["wm_final_coverage_per_seed"]


def test_planner_scene_changes_the_cache_key(tmp_path):
    """An expert that plans on another scene is another policy, so it must not reuse cached physics."""
    from modo_sim.bench.fidelity import run_benchmark
    from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

    kw = dict(expert_eps=[0], references=False, seeds=1, horizon=8, protocol="v0.2", workers=1, bootstrap=0,
              gt_cache=tmp_path)
    run_benchmark("oracle", **kw)
    run_benchmark("oracle", policy_xml=str(DEFAULT_SCENE_PATH), **kw)
    assert len(list(tmp_path.glob("*.npz"))) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="on Windows the oracle replay is not bit-exact with physics once rendering runs (an error of 0.016 seen on the Mesa CI runner), as golden physics differs off Linux")
def test_protocol_10_rolls_out_like_v02_and_reports_core_metrics():
    from modo_sim.bench.fidelity import run_benchmark

    kw = dict(expert_eps=[0, 0.5], references=True, seeds=2, horizon=40, workers=1, bootstrap=0)
    a = run_benchmark("oracle-true-velocity", protocol="1.0", **kw)
    b = run_benchmark("oracle-true-velocity", protocol="v0.2", **kw)
    for ra, rb in zip(a["policies"], b["policies"]):
        assert ra["gt_final_coverage_per_seed"] == rb["gt_final_coverage_per_seed"]
        assert ra["wm_final_coverage_per_seed"] == rb["wm_final_coverage_per_seed"]
        assert ra["gt_final_coverage_per_seed"] == ra["wm_final_coverage_per_seed"]  # exact physics
    s = a["summary"]
    assert s["protocol"] == "1.0" and s["protocol_version"] == "1.0"
    assert s["core"]["excluded"] == ["random", "hold"] and s["core"]["n_policies"] == 2


def test_command_line_default_is_protocol_10():
    import modo_sim.bench.fidelity as fidelity

    src = open(fidelity.__file__).read()
    assert 'p.add_argument("--protocol", choices=list(PROTOCOLS), default="1.0"' in src
    import modo_sim.cli as cli

    assert 'choices=["1.0", "v0.2", "matched", "1.1"], default="1.0"' in open(cli.__file__).read()
