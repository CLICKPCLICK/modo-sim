# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Result files with real-episode ground truth (issue #361), on a synthetic study: no real data needed."""
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from modo_sim.bench import real_results as rr
from modo_sim.bench.verify import check, check_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import family_holdout as fh  # noqa: E402

POLICIES = ["dp_a", "dp_b", "dp_c", "expert_eps0", "expert_eps0.25", "expert_eps0.5", "random", "hold"]
MEANS = [0.55, 0.7, 0.85, 0.97, 0.9, 0.8, 0.1, 0.05]
POSES = [f"pose{k:02d}" for k in range(12)]


def _study(n=len(POSES)):
    rng = np.random.default_rng(7)
    outcomes, episodes = {}, {}
    for name, m in zip(POLICIES, MEANS):
        g = np.clip(m + rng.normal(0, 0.05, n), 0, 1)
        w = np.clip(g + rng.normal(0, 0.04, n), 0, 1)
        outcomes[name] = (g.tolist(), w.tolist())
        episodes[name] = [{"start_pose_id": p, "video": f"videos/{name}_{p}.mp4", "tracker": "aruco-v1",
                           "date": "2026-12-26"} for p in POSES[:n]]
    return outcomes, episodes


def _result():
    outcomes, episodes = _study()
    return rr.build(outcomes, episodes, POSES, world_model="wm_test", robot="so-100", dataset="synthetic")


def test_build_gives_a_valid_result_that_verify_accepts():
    d = _result()
    assert rr.is_real(d) and rr.validate(d) == []
    s = d["summary"]
    assert s["ground_truth"] == "real" and s["seeds"] == len(POSES) and "protocol" not in s
    assert s["robot"] == "so-100" and "verdicts" in s and s["core"]["n_policies"] == 6
    status, msgs = check(json.loads(json.dumps(d)))
    assert (status, msgs) == ("OK", [])


def test_verify_checks_the_summary_and_the_provenance(tmp_path):
    d = _result()
    bad = copy.deepcopy(d)
    bad["summary"]["spearman"] = 0.0
    assert check(bad)[0] == "FAIL"
    bad = copy.deepcopy(d)
    del bad["policies"][1]["episodes"][3]["video"]
    status, msgs = check(bad)
    assert status == "FAIL" and any("lacks video" in m for m in msgs)
    bad = copy.deepcopy(d)
    bad["policies"][0]["episodes"][0]["start_pose_id"] = "pose99"
    assert any("start pose" in m for m in check(bad)[1])
    p = tmp_path / "real.json"
    p.write_text(json.dumps(d))
    assert check_file(p) == ("OK", [])


def test_validate_reports_each_problem():
    d = _result()
    bad = copy.deepcopy(d)
    bad["summary"]["protocol"] = "1.0"
    assert any("protocol" in m for m in rr.validate(bad))
    bad = copy.deepcopy(d)
    bad["summary"]["start_pose_ids"][1] = bad["summary"]["start_pose_ids"][0]
    assert any("repeated" in m for m in rr.validate(bad))
    bad = copy.deepcopy(d)
    bad["policies"][2]["episodes"] = bad["policies"][2]["episodes"][:-1]
    assert any("one record per start pose" in m for m in rr.validate(bad))
    bad = copy.deepcopy(d)
    bad["policies"][2]["episodes"][0]["tracker"] = ""
    assert any("tracker" in m for m in rr.validate(bad))
    assert rr.validate({"summary": {}, "policies": []}) == ["summary.ground_truth must be 'real'"]


def test_build_refuses_mismatched_provenance():
    outcomes, episodes = _study()
    episodes["dp_a"] = episodes["dp_a"][:5]
    with pytest.raises(ValueError, match="dp_a"):
        rr.build(outcomes, episodes, POSES, world_model="wm_test")


def test_family_holdout_reads_a_real_result(tmp_path):
    p = tmp_path / "real.json"
    p.write_text(json.dumps(_result()))
    names, G, W = fh.load(p)
    assert names == POLICIES and G.shape == W.shape == (len(POLICIES), len(POSES))
    out = fh.analyse(names, G, W, resamples=50)
    assert set(out["families"]) == {"diffusion", "planner"} and np.isfinite(out["pool"]["value"])
    assert fh.main([str(p), "--resamples", "20", "--out", str(tmp_path / "fh.json")]) == 0


def test_simulated_results_are_not_real():
    sim = json.loads((ROOT / "research/results/push_t/fidelity_oracle_mixed_80seeds_v02_kaggle_run79b.json").read_text())
    assert not rr.is_real(sim) and check(sim)[0] == "OK"


def test_metrics_version_matches_simulated_results():
    src = (ROOT / "modo_sim/bench/fidelity.py").read_text()
    assert re.search(r'"metrics_version": "([^"]+)"', src).group(1) == rr.METRICS_VERSION
