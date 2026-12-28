# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Run-time estimate (issue #479): pilot timing with a fake clock, worker scheduling, limits and the CLI flags."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from modo_sim.bench import estimate as E


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def test_fit_line_exact_and_clamped():
    assert E.fit_line([(5, 3.5), (15, 6.5)]) == pytest.approx((2.0, 0.3))
    assert E.fit_line([(5, 3.0), (15, 2.0)]) == (2.5, 0.0)            # falling time: no negative cost per step
    fixed, per = E.fit_line([(5, 0.4), (15, 1.6)])                    # negative intercept refitted through 0
    assert fixed == 0.0 and per == pytest.approx((5 * 0.4 + 15 * 1.6) / (25 + 225))
    with pytest.raises(ValueError):
        E.fit_line([(5, 1.0), (5, 2.0)])


def test_pilot_recovers_fixed_and_per_step_cost_with_a_fake_clock():
    clock = FakeClock()
    calls = []

    def run(h):
        calls.append(h)
        clock.t += 2.0 + 0.25 * h          # 2 s to load, 0.25 s per step
    t = E.pilot("p", run, (5, 15), clock)
    assert calls == [5, 15]
    assert t.fixed_s == pytest.approx(2.0) and t.per_step_s == pytest.approx(0.25)
    assert t.seconds(seeds=30, horizon=150) == pytest.approx(2.0 + 0.25 * 30 * 150)


def test_makespan():
    assert E.makespan([10, 10, 10, 10], 1) == 40
    assert E.makespan([10, 10, 10, 10], 2) == 20
    assert E.makespan([30, 10, 10, 10], 2) == 30          # one slow policy dominates
    assert E.makespan([5, 5], 8) == 5                     # more workers than policies
    assert E.makespan([], 3) == 0
    with pytest.raises(ValueError):
        E.makespan([1.0], 0)


def test_estimate_run_and_format():
    timings = [E.PolicyTiming("dp", 3.0, 0.01), E.PolicyTiming("expert", 1.0, 0.002), E.PolicyTiming("hold", 1.0, 0.0)]
    est = E.estimate_run(timings, seeds=30, horizon=150, workers=2, pilot_seconds=12.0)
    assert est.per_policy_s["dp"] == pytest.approx(3.0 + 0.01 * 4500)
    assert est.seconds == pytest.approx(max(48.0, 10.0 + 1.0))
    assert est.minutes == pytest.approx(0.8) and not est.over(None) and est.over(0.5) and not est.over(1.0)
    text = E.format_estimate(est, limit_minutes=0.5)
    assert "about 48 s" in text and "3 policies x 30 start states x 150 steps, 2 workers" in text
    assert "slowest policies: dp 48 s" in text and "WARNING: the estimate is over the limit of 0.5 min" in text
    assert "within the limit of 10 min" in E.format_estimate(est, 10)
    assert "WARNING" not in E.format_estimate(est) and "limit" not in E.format_estimate(est).split("\n")[2]
    long = E.estimate_run([E.PolicyTiming("x", 0.0, 1.0)], seeds=30, horizon=600, workers=1)
    assert "about 5.0 h" in E.format_estimate(long)


def test_estimate_benchmark_with_fake_evaluate_and_clock():
    clock = FakeClock()
    seen = []

    def evaluate(spec, cfg):
        seen.append((spec, cfg))
        clock.t += {"dp": 4.0, "expert": 1.0}[spec[0]] + {"dp": 0.02, "expert": 0.005}[spec[0]] * cfg["horizon"]
        return {"policy": f"{spec[0]}_{spec[1]}"}

    cfg = {"world_model": "oracle", "seeds": 30, "horizon": 150, "gt_cache": "/some/cache", "profile": True,
           "checkpoint": "x.ckpt", "deadline": 1.0, "first_seed": 200_000}
    est = E.estimate_benchmark([("dp", "a.pt"), ("expert", 0.5)], cfg, workers=1, evaluate=evaluate, clock=clock)
    assert [s for s, _ in seen] == [("dp", "a.pt")] * 2 + [("expert", 0.5)] * 2
    for _, c in seen:   # the pilot writes nothing: one start state, no cache, no checkpoint, no profiling
        assert c["seeds"] == 1 and c["gt_cache"] is None and c["first_seed"] == 200_000
        assert not {"checkpoint", "deadline", "profile"} & set(c)
    assert sorted(est.per_policy_s) == ["dp_a.pt", "expert_0.5"]
    assert est.per_policy_s["dp_a.pt"] == pytest.approx(4.0 + 0.02 * 4500)
    assert est.seconds == pytest.approx(94.0 + 1.0 + 0.005 * 4500)
    assert est.pilot_seconds == pytest.approx(2 * 4.0 + 0.02 * 20 + 2 * 1.0 + 0.005 * 20)


def test_run_benchmark_estimate_writes_nothing(monkeypatch, tmp_path):
    from modo_sim.bench import fidelity

    calls = []

    def fake(spec, cfg):
        calls.append(spec)
        return {"policy": spec[0]}
    monkeypatch.setattr(fidelity, "evaluate_policy", fake)
    monkeypatch.chdir(tmp_path)
    out = fidelity.run_benchmark("oracle", expert_eps=[0.0], seeds=4, horizon=20, workers=2,
                                 gt_cache=tmp_path / "cache", verbose=False, estimate=True)
    est = out["estimate"]
    assert set(out) == {"estimate"} and isinstance(est, E.Estimate)
    assert calls == [("expert", 0.0)] * 2 + [("random",)] * 2 + [("hold",)] * 2
    assert est.workers == 2 and est.seeds == 4 and est.horizon == 20
    assert list(tmp_path.iterdir()) == []


def test_fidelity_cli_estimate_exits_without_writing(tmp_path):
    """A real pilot (oracle world model, one scripted policy and the references) and the limit's exit code."""
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    args = [sys.executable, "-m", "modo_sim.bench.fidelity", "--world-model", "oracle", "--expert-eps", "0",
            "--seeds", "2", "--horizon", "10", "--out", "r.json"]
    r = subprocess.run([*args, "--estimate", "--time-limit", "0.0001"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "Estimated run time" in r.stdout and "WARNING: the estimate is over the limit" in r.stdout
    assert list(tmp_path.iterdir()) == []


def test_modo_eval_flags(monkeypatch, tmp_path, capsys):
    from modo_sim import cli

    est = E.estimate_run([E.PolicyTiming("expert", 1.0, 0.01)], seeds=2, horizon=10, workers=1)
    calls = []

    def fake_run_benchmark(wm, **kw):
        calls.append(kw)
        if kw.get("estimate"):
            return {"estimate": est}
        raise AssertionError("the benchmark itself must not run with --estimate")
    from modo_sim.bench import fidelity

    monkeypatch.setattr(fidelity, "run_benchmark", fake_run_benchmark)
    monkeypatch.chdir(tmp_path)
    base = ["--world-model", "oracle", "--env-id", "ModoPushL-v0", "--track", "quick", "--seeds", "2",
            "--skip-check", "--out", str(tmp_path / "res.json")]
    assert cli.main([*base, "--estimate"]) == 0
    assert "Estimated run time" in capsys.readouterr().out
    assert cli.main([*base, "--estimate", "--time-limit", "0.001"]) == 3
    assert "WARNING" in capsys.readouterr().out
    assert all(c["estimate"] for c in calls) and not Path(tmp_path / "res.json").exists()
    with pytest.raises(SystemExit):
        cli.main([*base, "--estimate", "--dry-run"])
