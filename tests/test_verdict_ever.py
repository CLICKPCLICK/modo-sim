# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Optional "success ever" verdict (issue #238): pass if coverage reached 0.95 at any step."""
import json
import sys

import pytest

from modo_sim.bench.fidelity import _policy_row
from modo_sim.bench.verdicts import VERDICT_COLUMNS, verdicts_by, verdicts_from_rows


def _rows():
    # Policy a reaches the target in physics, then is nudged away (final 0.90, best 0.97); the model ends at 0.96.
    return [{"policy": "a", "gt_final_coverage_per_seed": [0.90, 0.97, 0.20], "gt_max_coverage_per_seed": [0.97, 0.98, 0.30],
             "wm_final_coverage_per_seed": [0.96, 0.97, 0.10], "wm_max_coverage_per_seed": [0.96, 0.99, 0.40]},
            {"policy": "b", "gt_final_coverage_per_seed": [0.10, 0.30, 0.96], "gt_max_coverage_per_seed": [0.20, 0.96, 0.97],
             "wm_final_coverage_per_seed": [0.20, 0.30, 0.50], "wm_max_coverage_per_seed": [0.30, 0.96, 0.60]}]


def test_final_is_the_benchmark_verdict_and_ever_reads_the_best_coverage():
    rows = _rows()
    final = verdicts_by(rows)
    ref = verdicts_from_rows(rows, "gt_final_coverage_per_seed", "wm_final_coverage_per_seed", 0.95)
    assert {k: v for k, v in final.items() if k != "verdict"} == ref and final["verdict"] == "final"
    ever = verdicts_by(rows, "ever")
    assert ever["verdict"] == "ever"
    # final: a/s0 is a false pass (physics 0.90 fails, model 0.96 passes); ever: physics 0.97 passes too.
    assert final["per_policy"]["a"]["agreement"] == pytest.approx(2 / 3)
    assert ever["per_policy"]["a"]["agreement"] == pytest.approx(1.0)
    # b/s1 reached 0.96 in both only at its best: counted as a pass only by "ever".
    assert final["per_policy"]["b"]["agreement"] == pytest.approx(2 / 3)
    assert ever["per_policy"]["b"]["agreement"] == pytest.approx(2 / 3)    # b/s2: physics best 0.97, model 0.60
    assert ever["kappa"] != final["kappa"]


def test_old_rows_and_unknown_verdicts():
    old = [{k: v for k, v in r.items() if "max" not in k} for r in _rows()]
    assert verdicts_by(old, "ever") is None and verdicts_by(old) is not None
    with pytest.raises(ValueError, match="unknown verdict"):
        verdicts_by(_rows(), "sometimes")
    assert set(VERDICT_COLUMNS) == {"final", "ever"}


def test_rows_carry_the_best_coverage_of_every_start_state():
    r = _policy_row("p", [0.9, 0.2], [0.8, 0.3], [0.97, 0.4], [0.85, 0.5], [[1, 2, 3], [1, 2, 3]])
    assert r["gt_max_coverage_per_seed"] == [0.97, 0.4] and r["wm_max_coverage_per_seed"] == [0.85, 0.5]
    assert r["gt_max_coverage"] == pytest.approx(0.685)                 # the existing mean is unchanged


def test_default_summary_is_unchanged_and_ever_has_its_own_key(tmp_path, monkeypatch):
    from modo_sim.bench import fidelity as fb

    base = ["fidelity", "--world-model", "oracle", "--expert-eps", "0", "--no-references", "--seeds", "2",
            "--horizon", "8", "--bootstrap", "0"]
    monkeypatch.setattr(sys, "argv", base + ["--out", str(tmp_path / "d.json")])
    fb.main()
    monkeypatch.setattr(sys, "argv", base + ["--verdict", "ever", "--out", str(tmp_path / "e.json")])
    fb.main()
    d = json.loads((tmp_path / "d.json").read_text())
    e = json.loads((tmp_path / "e.json").read_text())
    assert "verdicts_ever" not in d["summary"] and e["summary"]["verdicts_ever"]["verdict"] == "ever"
    skip = {"verdicts_ever", "command"}                                 # the command line names --verdict and --out
    assert json.dumps({k: v for k, v in e["summary"].items() if k not in skip}, sort_keys=True) == \
        json.dumps({k: v for k, v in d["summary"].items() if k not in skip}, sort_keys=True)
    assert d["summary"]["verdicts"] == verdicts_from_rows(d["policies"], "gt_final_coverage_per_seed",
                                                          "wm_final_coverage_per_seed", 0.95)
