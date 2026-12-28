# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Spiral-search policy family for ModoInsert-v0 (issue #418)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.bench.policies import POLICY_KINDS, STATEFUL_KINDS, clone_policy, make_policy
from modo_sim.env.insert import SPIRAL_K_YAW, SPIRAL_MAX, SPIRAL_PERIOD, SPIRAL_RAMP, spiral_offset

ROOT = Path(__file__).resolve().parents[1]


def _state(yaw=0.1, y=0.1):
    s = np.zeros(11, np.float32)
    s[0:2] = (0.0, 0.25)
    s[5], s[6], s[7] = y, np.cos(yaw), np.sin(yaw)
    return s


def test_sweep_widens_around_the_aligned_point():
    assert spiral_offset(0, 0.2) == pytest.approx(SPIRAL_K_YAW * 0.2)
    late = [spiral_offset(k, 0.0) for k in range(SPIRAL_RAMP, SPIRAL_RAMP + SPIRAL_PERIOD)]
    assert max(late) == pytest.approx(SPIRAL_MAX, rel=0.01) and min(late) == pytest.approx(-SPIRAL_MAX, rel=0.01)
    early = [abs(spiral_offset(k, 0.0)) for k in range(SPIRAL_PERIOD // 2)]
    assert max(early) < SPIRAL_MAX


def test_named_registered_deterministic_and_stateful():
    a, b = make_policy(("spiral", 0.25)), make_policy(("spiral", 0.25))
    assert a.name == "spiral_eps0.25" and make_policy(("spiral", 0.0)).name == "spiral_eps0"
    assert "spiral" in POLICY_KINDS and "spiral" in STATEFUL_KINDS
    assert a.fingerprint != a.name and a.fingerprint != make_policy(("insertctl", 0.25)).fingerprint
    a.reset(5)
    b.reset(5)
    acts = [a([_state()]) for _ in range(30)]
    assert all(np.array_equal(x, b([_state()])) for x in acts)          # same seed, same actions
    a.reset(5)
    assert np.array_equal(a([_state()]), acts[0])                      # reset restarts the sweep
    c = clone_policy(("spiral", 0.25), a)
    c.reset(6)
    assert not all(np.array_equal(c([_state()]), x) for x in acts[:10])   # another seed, other noise
    noiseless = make_policy(("spiral", 0.0))
    noiseless.reset(0)
    first = [noiseless([_state()]) for _ in range(SPIRAL_PERIOD)]
    assert len({tuple(np.round(x, 6)) for x in first}) > 5              # the pressing point moves over time


def test_success_table_script(tmp_path):
    spec = importlib.util.spec_from_file_location("insert_policy_table", ROOT / "benchmarks" / "insert_policy_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "table.json"
    assert mod.main(["--eps", "0", "--seeds", "2", "--horizon", "20", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert {r["policy"] for r in res["policies"]} == {"insertctl_eps0", "spiral_eps0"}
    rows = mod.table_rows(res)
    assert len(rows) == 2 and all(0.0 <= r["success_rate"] <= 1.0 for r in rows)
