# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""TriFinger closed-loop ranking (#403) on a fixture pool of 3 tiny policies, with a fake simulator and model."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import trifinger_ranking as tr  # noqa: E402

ACH, DES = slice(0, 3), slice(45, 48)


def _first(start):
    o = np.zeros(97, np.float32)
    rng = np.random.default_rng(start)
    o[DES] = rng.uniform(-0.1, 0.1, 3)
    return o


class FakeEnv:
    """Cube moves towards where the policy's first torque says, by a step of 1 cm."""

    def reset(self, seed=None):
        self.o = _first(seed)
        return self.o.copy(), {}

    def step(self, a):
        d = self.o[DES] - self.o[ACH]
        n = np.linalg.norm(d)
        if n > 1e-9:
            self.o[ACH] += float(a[0]) * 0.01 * d / n
        return self.o.copy(), 0.0, False, False, {}


class FakeModel:
    """Same dynamics but a weaker push (model under-rates every policy a bit)."""

    def __init__(self, gain):
        self.gain = gain

    def step(self, obs, act):
        o = obs.copy()
        d = o[:, DES] - o[:, ACH]
        n = np.linalg.norm(d, axis=1, keepdims=True)
        o[:, ACH] += act[:, :1] * self.gain * 0.01 * d / np.maximum(n, 1e-9)
        return o


def _policy(skill, noise):
    rng = np.random.default_rng(int(skill * 100))

    def pol(obs):
        a = np.zeros(9, np.float32)
        a[0] = skill + noise * rng.standard_normal()
        return a
    return pol


POLICIES = {"weak": _policy(0.1, 0.0), "mid": _policy(0.5, 0.3), "strong": _policy(1.0, 0.0)}


def test_ranking_end_to_end(tmp_path):
    sim = tr.SimEvaluator(env=FakeEnv())
    model = tr.ModelEvaluator(FakeModel(0.8), sim.first_observation)
    log = tmp_path / "out" / "episodes.jsonl"
    out = tr.run_pool(POLICIES, [sim, model], list(range(8)), horizon=12, log=log)
    assert out["sim"]["strong"] == [1] * 8 and out["sim"]["weak"] == [0] * 8
    real_path = tmp_path / "real.json"
    real_path.write_text(json.dumps({"policies": {"weak": {"success_rate": 0.05}, "mid": {"success_rate": 0.4},
                                                  "strong": {"success_rate": 0.9}}}))
    real = tr.load_real(real_path, POLICIES)
    paths = tr.write_results(tmp_path / "out", out, real, n_boot=50)
    assert set(paths) == {"model_vs_sim", "sim_vs_real", "model_vs_real"}
    doc = json.loads(paths["sim_vs_real"].read_text())
    assert doc["summary"]["truth"] == "real" and len(doc["policies"]) == 3
    assert doc["summary"]["spearman"] is None or doc["summary"]["spearman"] > 0
    ms = json.loads(paths["model_vs_sim"].read_text())
    assert "ci95" in ms["summary"] and len(ms["policies"][0]["gt_success_per_seed"]) == 8


def test_resume_skips_finished_episodes(tmp_path):
    calls = {"n": 0}

    class Counting(tr.SimEvaluator):
        def episode(self, policy, start, horizon):
            calls["n"] += 1
            return super().episode(policy, start, horizon)

    sim = Counting(env=FakeEnv())
    log = tmp_path / "e.jsonl"
    tr.run_pool(POLICIES, [sim], [0, 1], 5, log)
    first = calls["n"]
    tr.run_pool(POLICIES, [sim], [0, 1, 2], 5, log)
    assert calls["n"] - first == 3          # only start state 2 is new, once per policy


def test_real_rates_are_checked(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"policies": {"weak": {"success_rate": 0.1}}}))
    with pytest.raises(ValueError, match="no real success rate"):
        tr.load_real(p, ["weak", "strong"])
    p.write_text(json.dumps({"policies": {"weak": {"success_rate": 1.5}}}))
    with pytest.raises(ValueError, match="not in"):
        tr.load_real(p, ["weak"])


def test_sim_reset_falls_back_to_global_seeds_when_the_env_rejects_a_seed():
    class NoSeedEnv:
        """Like trifinger_rl_datasets 1.0.3 with a newer simulator: reset(seed=...) raises AttributeError."""

        def reset(self, seed=None):
            if seed is not None:
                raise AttributeError("'SimTriFingerCubeEnv' object has no attribute 'seed'")
            return np.full(97, np.random.random(), np.float32), {}

    sim = tr.SimEvaluator(env=NoSeedEnv())
    a, b, c = sim.first_observation(3), sim.first_observation(3), sim.first_observation(4)
    np.testing.assert_array_equal(a, b)          # the same start state gives the same first observation
    assert not np.array_equal(a, c)
