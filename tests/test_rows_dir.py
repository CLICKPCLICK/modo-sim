# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""--rows-dir: a stopped run continues where it stopped and gives the same result."""

import json

from modo_sim.bench import fidelity


def _run(rows_dir, **kw):
    return fidelity.run_benchmark("oracle", expert_eps=(0.5,), seeds=2, horizon=12, bootstrap=0, rows_dir=rows_dir, **kw)


def test_rows_dir_resumes_and_matches(tmp_path, monkeypatch):
    plain = fidelity.run_benchmark("oracle", expert_eps=(0.5,), seeds=2, horizon=12, bootstrap=0)
    first = _run(tmp_path)
    saved = sorted(p.name for p in tmp_path.glob("*.json"))
    assert len(saved) == 3  # expert_eps0.5, random, hold
    assert not list(tmp_path.glob("*.tmp"))

    def boom(*a, **k):
        raise AssertionError("a saved policy was evaluated again")

    monkeypatch.setattr(fidelity, "evaluate_policy", boom)
    again = _run(tmp_path)
    for res in (first, again):
        assert [r["policy"] for r in res["policies"]] == [r["policy"] for r in plain["policies"]]
        for a, b in zip(res["policies"], plain["policies"]):
            assert a["gt_final_coverage_per_seed"] == b["gt_final_coverage_per_seed"]
            assert a["wm_final_coverage_per_seed"] == b["wm_final_coverage_per_seed"]
        assert res["summary"]["spearman"] == plain["summary"]["spearman"]


def test_rows_dir_never_reuses_rows_from_other_settings(tmp_path):
    _run(tmp_path)
    _run(tmp_path, velocity="controller")
    _run(tmp_path, first_seed=200_010)
    names = [p.name for p in tmp_path.glob("*.json")]
    assert len(names) == 9 and len(set(names)) == 9
    row = json.loads(next(tmp_path.glob("hold__*.json")).read_text())
    assert row["policy"] == "hold"
