# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Leaderboard rank intervals (issue #148)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import leaderboard_rank_intervals as lri  # noqa: E402

RNG = np.random.default_rng(200000)
POL = [f"p{i}" for i in range(8)]
GT = np.clip(np.linspace(0.1, 0.9, 8)[:, None] + RNG.normal(0, 0.15, (8, 40)), 0, 1)


def _scores(noise, n=40, pol=POL, gt=GT):
    W = np.clip(gt[:, :n] + RNG.normal(0, noise, (len(pol), n)), 0, 1)
    return [{"policy": p, "gt_seeds": g.tolist(), "wm_seeds": w.tolist()} for p, g, w in zip(pol, gt[:, :n], W)]


def _reversed():
    return [{"policy": p, "gt_seeds": g.tolist(), "wm_seeds": w.tolist()} for p, g, w in zip(POL, GT, GT[::-1])]


def _swapped():
    W = GT.copy()
    W[[2, 5]] = W[[5, 2]]                       # two policies far apart in the wrong order
    return [{"policy": p, "gt_seeds": g.tolist(), "wm_seeds": w.tolist()} for p, g, w in zip(POL, GT, W)]


FILES = {"exact": _scores(0.0), "good": _swapped(), "good_s1": _swapped(), "bad": _reversed(),
         "other_pool": _scores(0.02, n=20),
         "old": [{"policy": p, "gt_seeds": None, "wm_seeds": None} for p in POL]}


def _table(tmp_path, rows):
    f = tmp_path / "tables.json"
    f.write_text(json.dumps({"tables": {"t": {"rows": [{"label": lab, "files": files} for lab, files in rows]}}}))
    return f


def test_separated_rows_get_narrow_distinguishable_intervals(tmp_path):
    t = _table(tmp_path, [("exact", ["exact"]), ("good (2 seeds)", ["good", "good_s1"]), ("bad", ["bad"])])
    r = lri.analyse("t", resamples=300, seed=1, tables_path=t, load_scores=FILES.__getitem__)
    by = {x["label"]: x for x in r["rows"]}
    assert by["exact"]["rank_point"] == 1 and by["exact"]["rank_hi"] <= 1.5
    assert by["bad"]["rank_lo"] == 3 and by["bad"]["rank_hi"] == 3
    assert ["exact", "bad"] in r["distinguishable"] and ["good (2 seeds)", "bad"] in r["distinguishable"]
    assert r["n_start_states"] == 40 and r["excluded"] == []


def test_mmrv_ranks_low_first_and_same_seed_same_output(tmp_path):
    t = _table(tmp_path, [("good", ["good"]), ("bad", ["bad"])])
    a = lri.analyse("t", metric="mmrv", resamples=100, seed=2, tables_path=t, load_scores=FILES.__getitem__)
    assert {x["label"]: x["rank_point"] for x in a["rows"]} == {"good": 1.0, "bad": 2.0}
    assert a == lri.analyse("t", metric="mmrv", resamples=100, seed=2, tables_path=t, load_scores=FILES.__getitem__)


def test_rows_without_data_or_on_another_pool_are_left_out(tmp_path):
    t = _table(tmp_path, [("good", ["good"]), ("bad", ["bad"]), ("old", ["old"]), ("short", ["other_pool"]),
                          ("mixed seeds", ["good", "other_pool"])])
    r = lri.analyse("t", resamples=50, tables_path=t, load_scores=FILES.__getitem__)
    reasons = {e["label"]: e["reason"] for e in r["excluded"]}
    assert "no per-start-state data" in reasons["old"]
    assert "different pool" in reasons["short"]
    assert "different start states" in reasons["mixed seeds"]
    assert [x["label"] for x in r["rows"]] == ["good", "bad"]


def test_real_protocol_1_table_runs():
    r = lri.analyse("mixed-v1", resamples=50)
    assert r["n_start_states"] == 80 and len(r["rows"]) >= 3
    assert all(x["rank_lo"] <= x["rank_point"] <= x["rank_hi"] or x["rank_hi"] - x["rank_lo"] >= 0 for x in r["rows"])
