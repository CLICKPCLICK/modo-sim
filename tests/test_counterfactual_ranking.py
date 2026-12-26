# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Counterfactual action ranking (benchmarks/counterfactual_ranking.py, issue #243)."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import counterfactual_ranking as cf  # noqa: E402

SMALL = {"candidates": 5, "horizon": 20}


def test_candidates_are_graded_and_seeded():
    base = np.zeros((10, 2), np.float32)
    seqs, noise = cf.candidates(base, 5, 0.1, 1.0, 200000)
    assert seqs.shape == (5, 10, 2) and noise[0] == 0.0 and noise[1:] == list(np.linspace(0.1, 1.0, 4))
    assert np.array_equal(seqs[0], base) and np.abs(seqs).max() <= 1
    spread = [np.abs(s).mean() for s in seqs[1:]]
    assert spread == sorted(spread)                      # more noise, further from the planner
    assert np.array_equal(cf.candidates(base, 5, 0.1, 1.0, 200000)[0], seqs)


def test_score_state():
    s = cf.score_state(np.array([0.9, 0.5, 0.2]), np.array([0.8, 0.6, 0.1]))
    assert s == {"spearman": 1.0, "top1": True, "regret": 0.0}
    s = cf.score_state(np.array([0.9, 0.5, 0.2]), np.array([0.1, 0.6, 0.8]))
    assert s["spearman"] == -1.0 and not s["top1"] and abs(s["regret"] - 0.7) < 1e-12
    assert cf.score_state(np.array([0.3, 0.3, 0.3]), np.array([0.1, 0.2, 0.3]))["spearman"] is None


def test_oracle_ranks_candidates_like_physics_and_records_settings(tmp_path):
    res = cf.run("oracle", tmp_path, seeds=2, log=lambda m: None, **SMALL)
    assert res["summary"]["mean_spearman"] == 1.0 and res["summary"]["top1_rate"] == 1.0
    assert res["summary"]["mean_regret"] == 0.0
    for k, v in (("seeds", 2), ("candidates", 5), ("horizon", 20), ("first_seed", 200000)):
        assert res[k] == v
    assert res["batched"] is True                        # the oracle has the batch API (base-class fallback)
    assert json.loads((tmp_path / "counterfactual_ranking.json").read_text())["summary"] == res["summary"]


class Counting:
    """A stand-in model that records which API is used (ordering: the block moves with the summed pushes)."""

    context, privileged, name = 2, True, "counting"

    def __init__(self, batch: bool):
        self.calls = {"batch": 0, "single": 0}
        if batch:
            self.reset_batch, self.step_batch = self._reset_batch, self._step_batch

    def _reset_batch(self, frames, actions, states):
        self.calls["batch"] += 1
        self.p = np.asarray(states, np.float32)[:, :, [0, 1, 4, 5, 6, 7]].copy()
        return self.p

    def _step_batch(self, actions):
        self.p[:, -1, 2:4] += 0.001 * np.asarray(actions)
        return self.p[:, -1].copy()

    def reset(self, frames, actions, states):
        self.calls["single"] += 1
        self.q = np.asarray(states, np.float32)[:, [0, 1, 4, 5, 6, 7]].copy()
        return self.q

    def step(self, a):
        self.q[-1, 2:4] += 0.001 * np.asarray(a)
        return self.q[-1].copy()


def test_batch_api_is_used_when_available_and_resume(tmp_path, monkeypatch):
    ctx = cf.context(200000, 2, "ModoPushT-v0")
    seqs, _ = cf.candidates(np.zeros((5, 2), np.float32), 4, 0.2, 1.0, 1)
    b, s = Counting(batch=True), Counting(batch=False)
    pb, ps = cf.imagined_poses(b, ctx, seqs), cf.imagined_poses(s, ctx, seqs)
    assert b.calls == {"batch": 1, "single": 0} and s.calls == {"batch": 0, "single": 4}
    np.testing.assert_allclose(pb, ps, atol=1e-6)

    first = cf.run("oracle", tmp_path, seeds=2, log=lambda m: None, **SMALL)

    def boom(*a, **k):
        raise AssertionError("a finished start state was run again")

    monkeypatch.setattr(cf, "planner_sequence", boom)
    assert cf.run("oracle", tmp_path, seeds=2, log=lambda m: None, **SMALL)["summary"] == first["summary"]
