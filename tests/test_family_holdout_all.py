# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Leave-one-family-out for every stored mixed-family file (issue #368)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import family_holdout_all as fa  # noqa: E402
from family_holdout import analyse, load  # noqa: E402


@pytest.mark.parametrize("run", ["89h", "89i", "89j"])
def test_the_stored_single_file_analyses_are_reproduced(run):
    stored = json.loads((ROOT / f"research/results/analysis/family_holdout_mixed_large_run{run}.json").read_text())
    new = {"file": stored["file"]} | analyse(*load(ROOT / stored["file"]), stored["resamples"], stored["seed"])
    assert json.dumps(new, sort_keys=True) == json.dumps(stored, sort_keys=True)


def test_the_analysis_has_no_stale_entries():
    """Every analysed file still exists and still qualifies, in the same group.

    A result file committed after the analysis is not a failure here (adding a result must not break the test
    suite); ``python benchmarks/family_holdout_all.py --check`` lists it until the analysis is regenerated."""
    stored = json.loads(fa.OUT.read_text())
    now = {rel: g for rel, g, _ in fa.candidates()}
    assert set(stored["files"]) <= set(now), sorted(set(stored["files"]) - set(now))
    assert all(now[rel] == v["group"] for rel, v in stored["files"].items())
    groups = {v["group"] for v in stored["files"].values()}
    assert groups == {"a", "b"}
    for v in stored["files"].values():
        assert v["keep_references"] == (v["group"] == "b")
        assert ("reference" in v["families"]) == (v["group"] == "b")


def _write(path, names, n=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, name in enumerate(names):
        g = np.clip(0.9 - 0.1 * i + rng.normal(0, 0.05, n), 0, 1)
        rows.append({"policy": name, "gt_final_coverage": float(g.mean()), "wm_final_coverage": float(g.mean()),
                     "gt_final_coverage_per_seed": list(g), "wm_final_coverage_per_seed": list(g)})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"summary": {"env_id": "ModoPushT-v0"}, "policies": rows}))


def test_grouping_table_and_check(tmp_path, monkeypatch, capsys):
    res = tmp_path / "results"
    _write(res / "t" / "three.json", ["dp_a", "dp_b", "expert_eps0", "expert_eps0.5", "mpc_16_10", "random", "hold"])
    _write(res / "t" / "two.json", ["dp_a", "dp_b", "expert_eps0", "expert_eps0.5", "random", "hold"])
    _write(res / "t" / "one.json", ["dp_a", "dp_b", "dp_c", "random", "hold"])                 # one family: skipped
    _write(res / "analysis" / "x.json", ["dp_a", "expert_eps0", "mpc_16_10", "random", "hold"])  # analyses: skipped
    (res / "registry.json").write_text(json.dumps({"files": [{"path": "t/three.json", "status": "current"},
                                                             {"path": "t/two.json", "status": "current"}]}))
    doc = tmp_path / "results.md"
    doc.write_text("# R\n\n<!-- family-holdout-all -->\nSTALE-PLACEHOLDER\n<!-- /family-holdout-all -->\n")
    monkeypatch.setattr(fa, "RESULTS", res)
    monkeypatch.setattr(fa, "OUT", res / "analysis" / "family_holdout_all.json")
    monkeypatch.setattr(fa, "DOC", doc)
    monkeypatch.setattr(fa, "RESAMPLES", 50)
    assert {rel: g for rel, g, _ in fa.candidates()} == {"t/three.json": "a", "t/two.json": "b"}
    assert fa.main(["--check"]) == 1                                   # nothing written yet
    assert fa.main([]) == 0 and fa.main(["--check"]) == 0
    text = doc.read_text()
    assert "`t/three.json`" in text and "`t/two.json`" in text and "reference:" in text and "STALE-PLACEHOLDER" not in text
    out = json.loads(fa.OUT.read_text())
    assert out["files"]["t/three.json"]["across"]["n_families"] == 3
    doc.write_text(text.replace("| `t/two.json`", "| `t/2.json`"))   # a hand edit makes the table stale
    assert fa.main(["--check"]) == 1


def test_a_newly_committed_result_file_does_not_fail_the_suite(tmp_path, monkeypatch):
    res = tmp_path / "results"
    _write(res / "t" / "three.json", ["dp_a", "dp_b", "expert_eps0", "expert_eps0.5", "mpc_16_10", "random", "hold"])
    (res / "registry.json").write_text(json.dumps({"files": []}))
    doc = tmp_path / "results.md"
    doc.write_text("<!-- family-holdout-all -->\n<!-- /family-holdout-all -->\n")
    for k, v in (("RESULTS", res), ("OUT", res / "analysis" / "family_holdout_all.json"), ("DOC", doc),
                 ("RESAMPLES", 20)):
        monkeypatch.setattr(fa, k, v)
    (res / "analysis").mkdir()
    assert fa.main([]) == 0
    _write(res / "t" / "later.json", ["dp_a", "dp_b", "expert_eps0", "expert_eps0.5", "random", "hold"])
    stored, now = json.loads(fa.OUT.read_text()), {r for r, _, _ in fa.candidates()}
    assert set(stored["files"]) < now                     # the new file is simply not analysed yet
    assert fa.main(["--check"]) == 1                      # and --check says so
