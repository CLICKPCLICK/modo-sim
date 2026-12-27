# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""``fidelity.py --profile``: wall time per component, without changing any score (issue #380)."""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from modo_sim.bench import fidelity, profiling
from modo_sim.physics.mujoco_backend import MujocoBackend

ROOT = Path(__file__).resolve().parents[1]
SCORES = ("gt_final_coverage_per_seed", "wm_final_coverage_per_seed", "replay_t_err_cm@10/50/100")


@pytest.fixture(scope="module")
def tiny_wm(tmp_path_factory):
    """A small latent world model with random weights: it has the batch path and reads poses from latents."""
    import torch

    from modo_sim.neural.world_model import ModoWorldModel, WorldModelConfig

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("wm") / "wm.pt"
    ModoWorldModel(WorldModelConfig()).save(path)
    return str(path)


def _run(tmp_path, **kw):
    args = dict(world_model="oracle", expert_eps=[0.0], seeds=2, horizon=15, bootstrap=0, verbose=False)
    return fidelity.run_benchmark(**{**args, **kw})


def test_exclusive_times_and_absorbing_components():
    p = profiling.Profile()
    with p.section("ground_truth_loop"):
        time.sleep(0.02)
        with p.section("physics_step"):
            time.sleep(0.03)
        with p.section("policy"):
            time.sleep(0.01)
            with p.section("physics_step"):      # the expert's own planning stays "policy"
                time.sleep(0.02)
    with p.section("world_model"):
        with p.section("pose_reading"):          # always counted on its own
            time.sleep(0.01)
    assert p.calls == {"physics_step": 1, "policy": 1, "ground_truth_loop": 1, "pose_reading": 1, "world_model": 1}
    assert p.seconds["physics_step"] == pytest.approx(0.03, abs=0.015)
    assert p.seconds["policy"] == pytest.approx(0.03, abs=0.015)
    assert p.seconds["ground_truth_loop"] == pytest.approx(0.02, abs=0.015)
    assert p.seconds["world_model"] < 0.01
    q = profiling.Profile()
    q.merge(p.to_dict())
    q.merge(p.to_dict())
    assert q.calls["policy"] == 2 and q.seconds["policy"] == pytest.approx(2 * p.seconds["policy"], abs=1e-5)


def test_patching_is_undone_even_after_an_error():
    original = MujocoBackend.step
    with pytest.raises(RuntimeError):
        with profiling.patched([(MujocoBackend, "step", "physics_step")], profiling.Profile()):
            assert MujocoBackend.step is not original
            raise RuntimeError
    assert MujocoBackend.step is original


@pytest.mark.parametrize("batch", [False, True])
def test_profile_changes_no_score_and_names_the_components(tmp_path, tiny_wm, batch):
    plain = _run(tmp_path, world_model=tiny_wm, batch=batch)
    prof = _run(tmp_path, world_model=tiny_wm, batch=batch, profile=True, gt_cache=tmp_path / "gt")
    assert "profile" not in plain["summary"]
    for a, b in zip(plain["policies"], prof["policies"]):
        assert "_profile" not in b
        assert all(a[k] == b[k] for k in SCORES)
    s = prof["summary"]["profile"]
    assert s["machine_specific"] and s["batch"] is batch and s["workers"] == 1
    c = s["components"]
    for name in ("physics_step", "rendering", "policy", "world_model", "pose_reading", "ground_truth_cache",
                 "ground_truth_loop", "imagined_loop", "other"):
        assert c[name]["seconds"] >= 0 and c[name]["calls"] >= 1, name
    assert sum(x["seconds"] for x in c.values()) == pytest.approx(s["evaluate_seconds"], rel=1e-3, abs=1e-4)
    n_pol = len(prof["policies"])
    assert s["ground_truth"] == {"episodes": 2 * n_pol, "rolled_out": 2 * n_pol, "cache_hits": 0, "cache": True}
    assert (s["batch_sizes"] == [2]) is batch
    again = _run(tmp_path, world_model=tiny_wm, batch=batch, profile=True,
                 gt_cache=tmp_path / "gt")["summary"]["profile"]
    assert again["ground_truth"]["cache_hits"] == 2 * n_pol and again["ground_truth"]["rolled_out"] == 0
    assert MujocoBackend.step.__name__ == "step" and not hasattr(MujocoBackend.step, "__wrapped_by_profile__")


def test_cli_writes_the_profile(tmp_path):
    out = tmp_path / "r.json"
    cmd = [sys.executable, "benchmarks/fidelity.py", "--world-model", "oracle", "--expert-eps", "0", "--seeds", "1",
           "--horizon", "10", "--bootstrap", "0", "--no-references", "--profile", "--out", str(out)]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    s = json.loads(out.read_text())["summary"]["profile"]
    assert s["result_writing_seconds"] >= 0 and s["resumed"] is False and s["machine"]["cpu_count"]
