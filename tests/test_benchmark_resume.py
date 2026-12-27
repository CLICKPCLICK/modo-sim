# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Interruption and resume preserve benchmark results, ordering and completed work."""

import json
import os
import stat
import sys

import numpy as np
import pytest

from benchmarks import chaos_map, fqe_baseline
from modo_sim.bench import fidelity
from modo_sim.bench.checkpoint import Checkpoint, atomic_write, file_identity


def test_checkpoint_settings_and_failed_final_write(tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    input_model = tmp_path / "model.pt"
    input_model.write_bytes(b"original")
    settings = {"seeds": 3, "model": file_identity(input_model)}
    cp = Checkpoint.start(out, settings)
    cp.put_json("a", [0.25])
    with pytest.raises(ValueError, match="--resume"):
        Checkpoint.start(out, {"seeds": 3})
    with pytest.raises(ValueError, match="settings"):
        Checkpoint.start(out, {"seeds": 4}, resume=True)
    input_model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="settings"):
        Checkpoint.start(out, {"seeds": 3, "model": file_identity(input_model)}, resume=True)
    resumed = Checkpoint.start(out, settings, resume=True)
    assert resumed.get_json("a") == [0.25]

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr("modo_sim.bench.checkpoint.atomic_write", fail)
    with pytest.raises(OSError, match="disk full"):
        resumed.finish(out, {"ok": True})
    assert cp.path.exists() and not out.exists()


def test_chaos_cli_resume(tmp_path, monkeypatch):
    out = tmp_path / "chaos.json"
    args = ["chaos_map.py", "--seeds", "3", "--copies", "1", "--horizon", "2",
            "--expert-eps", "1", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    # The worker implementation is exercised against MuJoCo in the parallel test;
    # use a deterministic cheap worker here to isolate interruption and CLI metadata.
    def original(job):
        return job[1], [float(job[1] % 5) / 10, 0.2]

    calls = []

    def interrupted(job):
        calls.append(job[1])
        if len(calls) == 2:
            raise InterruptedError("time limit")
        return original(job)

    monkeypatch.setattr(chaos_map, "_seed_job", interrupted)
    with pytest.raises(InterruptedError):
        chaos_map.main()
    partial = Checkpoint(str(out) + ".partial.sqlite3")
    assert partial.get_json("0:200000") is not None and not out.exists()

    def remaining(job):
        calls.append(job[1])
        return original(job)

    monkeypatch.setattr(chaos_map, "_seed_job", remaining)
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    chaos_map.main()
    resumed = json.loads(out.read_text())
    assert calls == [200000, 200001, 200001, 200002]
    assert not partial.path.exists()
    monkeypatch.setattr(sys, "argv", args)
    chaos_map.main()
    fresh = json.loads(out.read_text())
    for result in (fresh, resumed):
        for policy in result["policies"]:
            policy.pop("minutes")
    assert json.dumps(resumed) == json.dumps(fresh)


def test_chaos_parallel_checkpoint(tmp_path):
    out = tmp_path / "chaos.json"
    cp = Checkpoint.start(out, {})
    args = ([("chase", 0.0)], 3, 200000, 2, 1, 0.0005, 0.1)
    fresh = chaos_map.chaos_map(*args)
    parallel = chaos_map.chaos_map(*args, workers=2, checkpoint=cp)
    assert all(cp.get_json(f"0:{seed}") is not None for seed in range(200000, 200003))
    resumed = chaos_map.chaos_map(*args, workers=2, checkpoint=cp)
    for result in (fresh, parallel, resumed):
        result["policies"][0].pop("minutes")
    assert fresh == parallel == resumed


def test_fidelity_cli_resume(tmp_path, monkeypatch):
    out = tmp_path / "fidelity.json"
    args = ["fidelity.py", "--world-model", "oracle", "--seeds", "3", "--horizon", "4",
            "--bootstrap", "0", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    ground_truth = fidelity.cached_ground_truth
    imagination = fidelity.run_imagined
    gt_calls, im_calls = [], []

    def tracked_gt(cache, policy, seed, *args, **kwargs):
        gt_calls.append((policy.name, seed))
        return ground_truth(cache, policy, seed, *args, **kwargs)

    def interrupted(policy, wm, states, frames, actions, seed, *args, **kwargs):
        im_calls.append((policy.name, seed, kwargs.get("replay", False)))
        if seed == 200001 and kwargs.get("replay", False):
            raise InterruptedError("time limit")
        return imagination(policy, wm, states, frames, actions, seed, *args, **kwargs)

    monkeypatch.setattr(fidelity, "cached_ground_truth", tracked_gt)
    monkeypatch.setattr(fidelity, "run_imagined", interrupted)
    with pytest.raises(InterruptedError):
        fidelity.main()
    partial = Checkpoint(str(out) + ".partial.sqlite3")
    assert partial.get_arrays("0:gt:200001") is not None
    assert partial.get_arrays("0:imag:200000") is not None
    assert partial.get_arrays("0:closed-loop:200001") is not None
    assert not out.exists()

    def remaining(policy, wm, states, frames, actions, seed, *args, **kwargs):
        im_calls.append((policy.name, seed, kwargs.get("replay", False)))
        return imagination(policy, wm, states, frames, actions, seed, *args, **kwargs)

    monkeypatch.setattr(fidelity, "run_imagined", remaining)
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    fidelity.main()
    resumed = out.read_text()
    assert gt_calls.count(("random", 200001)) == 1
    assert im_calls.count(("random", 200000, False)) == 1
    assert im_calls.count(("random", 200001, False)) == 1
    assert not partial.path.exists()
    monkeypatch.setattr(sys, "argv", args)
    fidelity.main()
    assert out.read_text() == resumed


def test_fidelity_parallel_checkpoint(tmp_path):
    cp = Checkpoint.start(tmp_path / "fidelity.json", {})
    args = dict(seeds=2, horizon=4, bootstrap=0, workers=2)
    first = fidelity.run_benchmark("oracle", checkpoint=cp, **args)
    assert cp.get_arrays("0:imag:200000") is not None
    assert cp.get_arrays("1:imag:200001") is not None
    resumed = fidelity.run_benchmark("oracle", checkpoint=cp, **args)
    assert json.dumps(first) == json.dumps(resumed)


def test_fqe_expert_resume(tmp_path, monkeypatch):
    states = fqe_baseline.start_states(200000, 3)
    fresh = fqe_baseline.expert_actions(states)
    cp = Checkpoint.start(tmp_path / "fqe.json", {})
    to_delta = fqe_baseline.to_delta
    calls = []

    def interrupted(pos, state, backend):
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError("time limit")
        return to_delta(pos, state, backend)

    monkeypatch.setattr(fqe_baseline, "to_delta", interrupted)
    with pytest.raises(InterruptedError):
        fqe_baseline.expert_actions(states, cp, "start")
    assert cp.get_arrays("start:0") is not None and cp.get_arrays("start:1") is None

    def remaining(pos, state, backend):
        calls.append(1)
        return to_delta(pos, state, backend)

    monkeypatch.setattr(fqe_baseline, "to_delta", remaining)
    result = fqe_baseline.expert_actions(states, cp, "start")
    assert len(calls) == 4
    np.testing.assert_array_equal(fresh, result)
    cp.finish(tmp_path / "fqe.json", {"actions": result.tolist()})
    assert not cp.path.exists()


def test_fidelity_batch_resume(tmp_path, monkeypatch):
    import torch
    from modo_sim.neural.world_model import ModoWorldModel, WorldModelConfig

    torch.manual_seed(0)
    model = tmp_path / "wm.pt"
    ModoWorldModel(WorldModelConfig()).save(model)
    cp = Checkpoint.start(tmp_path / "batch.json", {})
    kwargs = dict(seeds=2, horizon=5, bootstrap=0, batch=True)
    # The CLI checkpoints even an uninterrupted run. Use the same thread
    # settings on both paths: PyTorch's multithreaded reductions can differ
    # in their last bits from the checkpoint's single-threaded execution.
    fresh_cp = Checkpoint.start(tmp_path / "fresh.json", {})
    fresh = fidelity.run_benchmark(str(model), checkpoint=fresh_cp, **kwargs)
    original = fidelity.run_imagined_batch
    calls = []

    def interrupted(*args, **kwargs):
        calls.append(kwargs.get("replay", False))
        if kwargs.get("replay", False):
            raise InterruptedError("time limit")
        return original(*args, **kwargs)

    monkeypatch.setattr(fidelity, "run_imagined_batch", interrupted)
    with pytest.raises(InterruptedError):
        fidelity.run_benchmark(str(model), checkpoint=cp, **kwargs)
    assert cp.get_arrays("0:gt:200000") is not None
    assert cp.get_arrays("0:batch-closed-loop") is not None

    def remaining(*args, **kwargs):
        calls.append(kwargs.get("replay", False))
        return original(*args, **kwargs)

    monkeypatch.setattr(fidelity, "run_imagined_batch", remaining)
    resumed = fidelity.run_benchmark(str(model), checkpoint=cp, **kwargs)
    assert calls == [False, True, True, False, True]
    assert json.dumps(fresh) == json.dumps(resumed)


def test_fqe_cli_resume(tmp_path, monkeypatch):
    # Tiny local FQE pool: no downloaded policy weights, but real logged data,
    # expert planning, fitted Q evaluations and report assembly.
    monkeypatch.setattr(fqe_baseline, "DP_STEPS", ())
    pool = ["expert_eps0", "expert_eps0.25", "expert_eps0.5", "random", "hold"]
    monkeypatch.setattr(fqe_baseline, "POOL", pool)
    monkeypatch.setattr(fqe_baseline, "ROOT", tmp_path)
    ref = tmp_path / "research" / "results" / fqe_baseline.REFERENCE
    ref.parent.mkdir(parents=True)
    ref.write_text(json.dumps({"policies": [{"policy": n, "gt_final_coverage": i / 5}
                                            for i, n in enumerate(pool)]}))
    out, cache = tmp_path / "fqe.json", tmp_path / "cache"
    args = ["fqe_baseline.py", "--random-episodes", "1", "--expert-episodes", "0", "--horizon", "1",
            "--seeds", "2", "--iters", "1", "--steps", "1", "--batch", "1", "--noise-samples", "1",
            "--fqe-seeds", "1", "--cache", str(cache), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    original = fqe_baseline.expert_actions
    convert = fqe_baseline.to_delta
    planned = []

    def track(states, checkpoint, phase):
        def delta(pos, state, backend):
            planned.append(phase)
            if planned == ["next", "start", "start"]:
                raise InterruptedError("time limit")
            return convert(pos, state, backend)

        with monkeypatch.context() as m:
            m.setattr(fqe_baseline, "to_delta", delta)
            return original(states, checkpoint, phase)

    monkeypatch.setattr(fqe_baseline, "expert_actions", track)
    with pytest.raises(InterruptedError):
        fqe_baseline.main()
    cp = Checkpoint(str(out) + ".partial.sqlite3")
    assert cp.get_arrays("next:0") is not None and cp.get_arrays("start:0") is not None
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    original_fqe = fqe_baseline.fqe
    trained = []

    def interrupted_fqe(*args, **kwargs):
        trained.append(1)
        if len(trained) == 3:
            raise InterruptedError("training interrupted")
        return original_fqe(*args, **kwargs)

    monkeypatch.setattr(fqe_baseline, "fqe", interrupted_fqe)
    with pytest.raises(InterruptedError, match="training interrupted"):
        fqe_baseline.main()
    assert cp.get_json("estimate:expert_eps0:0") is not None
    assert cp.get_json("estimate:expert_eps0.25:0") is not None

    def resumed_fqe(*args, **kwargs):
        trained.append(1)
        return original_fqe(*args, **kwargs)

    monkeypatch.setattr(fqe_baseline, "fqe", resumed_fqe)
    fqe_baseline.main()
    assert len(trained) == 6  # two completed estimates were not trained again
    resumed = json.loads(out.read_text())
    assert planned == ["next", "start", "start", "start"]
    assert not cp.path.exists()
    # Force a fresh expert planning pass while keeping the identical logged input.
    for file in cache.glob("*_expert_*.npz"):
        file.unlink()
    monkeypatch.setattr(fqe_baseline, "expert_actions", original)
    monkeypatch.setattr(fqe_baseline, "fqe", original_fqe)
    monkeypatch.setattr(sys, "argv", args)
    fqe_baseline.main()
    fresh = json.loads(out.read_text())
    for report in (fresh, resumed):
        report.pop("minutes")
    assert json.dumps(fresh) == json.dumps(resumed)

@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_atomic_write_uses_normal_mode_and_preserves_existing_mode(tmp_path):
    regular = tmp_path / "regular.json"
    atomic = tmp_path / "atomic.json"
    regular.write_text("plain")
    atomic_write(atomic, b"atomic")
    assert stat.S_IMODE(regular.stat().st_mode) == stat.S_IMODE(atomic.stat().st_mode)
    atomic.chmod(0o640)
    atomic_write(atomic, b"replace")
    assert stat.S_IMODE(atomic.stat().st_mode) == 0o640
    assert atomic.read_bytes() == b"replace"


def test_chaos_timed_stop_parallel_resume_different_worker_count(tmp_path, monkeypatch, capsys):
    out = tmp_path / "chaos.json"
    args = ["chaos_map.py", "--seeds", "4", "--copies", "1", "--horizon", "2",
            "--expert-eps", "1", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args + ["--workers", "2", "--max-minutes", "0.0000001"])
    with pytest.raises(SystemExit) as err:
        chaos_map.main()
    assert err.value.code == 3
    assert "rerun with --resume" in capsys.readouterr().out
    cp = Checkpoint(str(out) + ".partial.sqlite3")
    assert 1 <= cp.count() <= 2
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", args + ["--workers", "1", "--resume"])
    chaos_map.main()
    resumed = json.loads(out.read_text())
    assert not cp.path.exists()
    monkeypatch.setattr(sys, "argv", args + ["--workers", "1"])
    chaos_map.main()
    fresh = json.loads(out.read_text())
    for result in (resumed, fresh):
        for row in result["policies"]:
            row.pop("minutes")
    assert json.dumps(resumed) == json.dumps(fresh)


def test_fidelity_timed_stop_and_signature_changes(tmp_path, monkeypatch):
    out = tmp_path / "fidelity.json"
    args = ["fidelity.py", "--world-model", "oracle", "--seeds", "2", "--horizon", "4",
            "--bootstrap", "0", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args + ["--workers", "2", "--max-minutes=0.0000001"])
    with pytest.raises(SystemExit) as err:
        fidelity.main()
    assert err.value.code == 3
    cp = Checkpoint(str(out) + ".partial.sqlite3")
    assert 1 <= cp.count() <= 2 and not out.exists()

    for changed in (["--velocity", "sg"], ["--protocol", "matched"], ["--shift", "heavy"],
                    ["--env-id", "ModoPushL-v0"]):
        monkeypatch.setattr(sys, "argv", args + ["--resume"] + changed)
        with pytest.raises(ValueError, match="settings"):
            fidelity.main()
    with monkeypatch.context() as m:
        m.setattr(fidelity, "code_identity", lambda: "different code")
        m.setattr(sys, "argv", args + ["--resume"])
        with pytest.raises(ValueError, match="settings"):
            fidelity.main()

    monkeypatch.setattr(sys, "argv", args + ["--workers", "1", "--resume"])
    fidelity.main()
    resumed = out.read_text()
    assert not cp.path.exists()
    monkeypatch.setattr(sys, "argv", args + ["--workers", "1"])
    fidelity.main()
    assert out.read_text() == resumed


def test_fqe_timed_stop_retains_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(fqe_baseline, "DP_STEPS", ())
    pool = ["expert_eps0", "expert_eps0.25", "expert_eps0.5", "random", "hold"]
    monkeypatch.setattr(fqe_baseline, "POOL", pool)
    monkeypatch.setattr(fqe_baseline, "ROOT", tmp_path)
    ref = tmp_path / "research" / "results" / fqe_baseline.REFERENCE
    ref.parent.mkdir(parents=True)
    ref.write_text(json.dumps({"policies": [{"policy": n, "gt_final_coverage": i / 5}
                                            for i, n in enumerate(pool)]}))
    out, cache = tmp_path / "fqe.json", tmp_path / "cache"
    args = ["fqe_baseline.py", "--random-episodes", "1", "--expert-episodes", "0", "--horizon", "1",
            "--seeds", "2", "--iters", "1", "--steps", "1", "--batch", "1", "--noise-samples", "1",
            "--fqe-seeds", "2", "--cache", str(cache), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args + ["--max-minutes", "0.0000001"])
    with pytest.raises(SystemExit) as err:
        fqe_baseline.main()
    assert err.value.code == 3
    cp = Checkpoint(str(out) + ".partial.sqlite3")
    assert cp.count() == 1 and not out.exists()
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    fqe_baseline.main()
    resumed = json.loads(out.read_text())
    assert not cp.path.exists()
    monkeypatch.setattr(sys, "argv", args)
    fqe_baseline.main()
    fresh = json.loads(out.read_text())
    for report in (fresh, resumed):
        report.pop("minutes")
    assert json.dumps(fresh) == json.dumps(resumed)


def test_fidelity_resume_refuses_changed_ppo_checkpoint(tmp_path, monkeypatch):
    model = tmp_path / "ppo.zip"
    model.write_bytes(b"first")
    out = tmp_path / "fidelity.json"
    args = ["fidelity.py", "--world-model", "oracle", "--ppo-policies", str(model),
            "--out", str(out), "--seeds", "2", "--horizon", "4"]
    monkeypatch.setattr(sys, "argv", args)

    def interrupted(*args, **kwargs):
        assert kwargs["extra_specs"] == [("ppo", str(model))]
        raise InterruptedError("time limit")

    monkeypatch.setattr(fidelity, "run_benchmark", interrupted)
    with pytest.raises(InterruptedError):
        fidelity.main()
    model.write_bytes(b"changed")
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    with pytest.raises(ValueError, match="settings"):
        fidelity.main()
