# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Leave-one-family-out ranking analysis (issue #151)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import family_holdout as fh  # noqa: E402

NAMES = ["dp_a", "dp_b", "dp_c", "expert_eps0", "expert_eps0.25", "expert_eps0.5", "mpc_1", "mpc_2", "mpc_3",
         "random", "hold"]


def _data(break_planner=False, n=40):
    rng = np.random.default_rng(200000)
    means = np.array([0.30, 0.35, 0.40, 0.80, 0.70, 0.60, 0.50, 0.55, 0.45, 0.10, 0.12])
    G = np.clip(means[:, None] + rng.normal(0, 0.05, (11, n)), 0, 1)
    W = G.copy()
    if break_planner:                       # the model reverses the planner family's internal order
        W[[3, 5]] = W[[5, 3]]
    return G, W


def test_families_from_names():
    assert [fh.family(n) for n in ("dp_x", "bc_y", "expert_eps0", "sched_late", "mpc_8", "cem_eps0", "chase_eps0",
                                   "random", "hold")] == ["diffusion", "bc", "planner", "scheduled", "mpc", "cem",
                                                          "chase", "reference", "reference"]


def test_perfect_model_scores_one_everywhere():
    r = fh.analyse(NAMES, *_data(), resamples=100)
    assert set(r["families"]) == {"diffusion", "planner", "mpc"}
    assert r["pool"]["value"] == pytest.approx(1.0) and r["across"]["value"] == pytest.approx(1.0)
    assert all(d["value"] == pytest.approx(1.0) for d in r["within"].values())
    assert all(d["value"] == pytest.approx(1.0) for d in r["leave_one_out"].values())


def test_a_broken_family_shows_within_and_leaving_it_out_repairs_the_pool():
    r = fh.analyse(NAMES, *_data(break_planner=True), resamples=200)
    assert r["within"]["planner"]["value"] == pytest.approx(-1.0)
    assert r["within"]["diffusion"]["value"] == pytest.approx(1.0)
    assert r["leave_one_out"]["planner"]["value"] == pytest.approx(1.0)
    assert r["leave_one_out"]["planner"]["value"] > r["pool"]["value"]
    assert r["leave_one_out"]["diffusion"]["value"] < 1.0
    lo, hi = r["pool"]["lo"], r["pool"]["hi"]
    assert lo <= hi


def test_references_and_cli(tmp_path):
    G, W = _data()
    r = fh.analyse(NAMES, G, W, resamples=20, keep_references=False)
    assert "reference" not in r["families"]
    r2 = fh.analyse(NAMES, G, W, resamples=20, keep_references=True)
    assert r2["families"]["reference"] == ["random", "hold"] and "reference" not in r2["within"]
    assert fh.analyse(NAMES, G, W, resamples=30, seed=5) == fh.analyse(NAMES, G, W, resamples=30, seed=5)
    rows = [{"policy": n, "gt_final_coverage_per_seed": g.tolist(), "wm_final_coverage_per_seed": w.tolist()}
            for n, g, w in zip(NAMES, G, W)]
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"summary": {}, "policies": rows}))
    out = tmp_path / "o.json"
    assert fh.main([str(f), "--resamples", "20", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["file"] == str(f)
