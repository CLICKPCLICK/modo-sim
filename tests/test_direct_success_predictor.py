# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Direct success predictor (issue #493): classifier, leakage rule, leave-one-policy-out and the script."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from modo_sim.bench import direct_predictor as dp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import direct_success_predictor as dsp  # noqa: E402


def test_descriptor_from_pool_names():
    np.testing.assert_allclose(dp.describe("dp_pusht_state_step10000"), [1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(dp.describe("dp_pusht_state_step100000"), [1, 0, 0, 0, 1, 0])
    np.testing.assert_allclose(dp.describe("expert_eps0.25"), [0, 1, 0, 0, 0, 0.25])
    np.testing.assert_allclose(dp.describe("hold"), [0, 0, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="no descriptor"):
        dp.describe("cem_eps0")


def _records(rng, n=80, first=100000, flip=None):
    """Synthetic records: the planner passes when the start coverage is high, hold never, random rarely."""
    out = {}
    for name, rule in (("expert_eps0", lambda c: c > 0.4), ("expert_eps0.5", lambda c: c > 0.7),
                       ("random", lambda c: c > 0.95), ("hold", lambda c: np.zeros_like(c, bool))):
        S = rng.normal(size=(n, 11))
        yaw = rng.uniform(-np.pi, np.pi, n)
        S[:, 6], S[:, 7] = np.cos(yaw), np.sin(yaw)
        c = rng.uniform(0, 1, n)
        passed = rule(c)
        if name == flip:
            passed = ~passed
        out[name] = {"seeds": list(range(first, first + n)), "start_state": S, "start_coverage": c,
                     "passed": passed}
    return out


def test_classifier_learns_who_passes_where():
    rng = np.random.default_rng(0)
    rec = _records(rng)
    S = rng.normal(size=(200, 11))
    S[:, 6], S[:, 7] = 1.0, 0.0
    c = np.linspace(0, 1, 200)
    X = dp.start_features(S, c)
    p = dp.in_pool_predict(rec, X, list(rec))
    assert p["expert_eps0"].mean() > p["expert_eps0.5"].mean() > p["hold"].mean()
    assert p["expert_eps0"][-20:].mean() > 0.8 and p["expert_eps0"][:20].mean() < 0.2
    assert np.all(p["hold"] < 0.15)


def test_leakage_rule_refuses_benchmark_start_states():
    rng = np.random.default_rng(1)
    for first in (900000, 200000, 600000):
        with pytest.raises(ValueError, match="not allowed"):
            dp.in_pool_predict(_records(rng, n=5, first=first), np.zeros((1, 7)), ["hold"])
    dp.in_pool_predict(_records(rng, n=5, first=150000), np.zeros((1, 7)), ["hold"])


def test_leave_one_policy_out_never_sees_the_held_out_policy():
    rng = np.random.default_rng(2)
    rec = _records(np.random.default_rng(3))
    X = dp.start_features(rng.normal(size=(30, 11)), rng.uniform(0, 1, 30))
    a = dp.lopo_predict(rec, X, list(rec))
    b = dp.lopo_predict(_records(np.random.default_rng(3), flip="expert_eps0.5"), X, list(rec))
    np.testing.assert_array_equal(a["expert_eps0.5"], b["expert_eps0.5"])      # its own labels are unused
    assert not np.allclose(a["expert_eps0"], b["expert_eps0"])                  # the others' models use them
    # an unseen family (hold) gets no family-specific term: same prediction as any other unseen-family name
    np.testing.assert_allclose(a["hold"], dp.SuccessClassifier().fit(
        *dp._stack(rec, skip="hold")).predict_proba(["hold"] * len(X), X))


def test_script_runs_physics_only_on_training_seeds(tmp_path, monkeypatch):
    """Leakage test of the whole script: physics is never run on an evaluation or benchmark start state."""
    from modo_sim.bench import protocol

    called = []
    real = protocol.run_ground_truth

    def spy(policy, seed, *args, **kwargs):
        called.append(seed)
        return real(policy, seed, *args, **kwargs)

    monkeypatch.setattr(protocol, "run_ground_truth", spy)
    out, lopo = tmp_path / "a.json", tmp_path / "b.json"
    assert dsp.main(["--policies", "expert_eps0", "random", "hold", "--episodes", "3", "--horizon", "6",
                     "--eval-seeds", "4", "--out", str(out), "--out-lopo", str(lopo)]) == 0
    assert sorted(set(called)) == [120000, 120001, 120002] and len(called) == 9
    for path, signal in ((out, "direct success predictor"), (lopo, "direct success predictor, policy left out")):
        d = json.loads(path.read_text())
        assert d["kind"] == "baseline_scores" and d["signal"] == signal
        assert d["start_states"] == {"env_id": "ModoPushT-v0", "first_seed": 900000, "n": 4}
        assert set(d["per_start_state"]) == {"expert_eps0", "random", "hold"}
        assert all(len(v) == 4 and all(0 <= x <= 1 for x in v) for v in d["per_start_state"].values())
    assert not Path(str(out) + ".partial.sqlite3").exists()


def test_script_refuses_benchmark_or_overlapping_seeds(tmp_path):
    with pytest.raises(ValueError, match="not allowed"):
        dsp.main(["--policies", "hold", "--first-seed", "899999", "--episodes", "2", "--out",
                  str(tmp_path / "a.json"), "--out-lopo", str(tmp_path / "b.json")])
    with pytest.raises(ValueError, match="overlap"):
        dsp.main(["--policies", "hold", "--first-seed", "100", "--episodes", "5", "--eval-first-seed", "102",
                  "--out", str(tmp_path / "c.json"), "--out-lopo", str(tmp_path / "d.json")])
