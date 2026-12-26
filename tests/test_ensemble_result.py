# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Seed-ensemble result files (scripts/ensemble_result.py, issue #237)."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from modo_sim.bench import verify as vf

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ensemble_result", ROOT / "scripts" / "ensemble_result.py")
er = importlib.util.module_from_spec(spec)
spec.loader.exec_module(er)
INPUTS = [er.RESULTS / f for files in er.HEADLINE.values() for f in files]


@pytest.mark.parametrize("path", INPUTS, ids=[p.name for p in INPUTS])
def test_recomputed_metrics_match_verify_for_each_input(path):
    d = json.loads(path.read_text())
    errors: list[str] = []
    vf._compare(errors, "summary", d["summary"], er.recompute(d["policies"]))
    assert errors == []
    one = er.ensemble([path, path])                       # an ensemble of a file with itself is that file
    for k in ("spearman", "mmrv", "mean_abs_gap", "kendall_tau_b"):
        assert one["summary"][k] == pytest.approx(d["summary"][k], abs=1e-9)


def _comparable(doc):
    """The result without the input files' SHA-256 (a checkout may change their line endings, e.g. on Windows) and
    without the code commit the script records (it is the commit of whatever checkout regenerates the file),
    flattened to (path, value) pairs so numbers can be compared with a tolerance."""
    flat = {}

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if k not in ("sha256", "git_commit"):
                    walk(v, f"{path}/{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}")
        else:
            flat[path] = x

    walk(doc, "")
    return flat


def test_committed_ensembles_are_regenerated_by_the_script_and_verify():
    for name, files in er.HEADLINE.items():
        out = er.RESULTS / "analysis" / name
        fresh = er.ensemble([er.RESULTS / f for f in files],
                            "World Model v0, GPU, large dynamics, random + 20% expert data, ensemble of 3 seeds")
        assert _comparable(json.loads(out.read_text())) == pytest.approx(_comparable(json.loads(json.dumps(fresh)))), name
        assert vf.check_file(out) == ("OK", [])
        assert len(fresh["summary"]["ensemble_of"]) == 3


def _tmp(tmp_path, name, doc):
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return p


def test_mismatched_start_states_or_pools_are_refused(tmp_path):
    a_path, b_path = INPUTS[0], INPUTS[1]
    b = json.loads(b_path.read_text())
    moved = copy.deepcopy(b)                              # physics scores of other start states
    r = moved["policies"][0]
    r["gt_final_coverage_per_seed"] = [min(1.0, x + 0.01) for x in r["gt_final_coverage_per_seed"]]
    r["gt_final_coverage"] = sum(r["gt_final_coverage_per_seed"]) / len(r["gt_final_coverage_per_seed"])
    moved["summary"].pop("metrics_version", None)        # keep the file verifiable after the edit
    with pytest.raises(ValueError, match="physics scores"):
        er.ensemble([a_path, _tmp(tmp_path, "moved.json", moved)])
    pool = copy.deepcopy(b)
    pool["policies"] = pool["policies"][:-1]
    pool["summary"]["n_policies"] -= 1
    pool["summary"].pop("metrics_version", None)
    with pytest.raises(ValueError, match="policy pool"):
        er.ensemble([a_path, _tmp(tmp_path, "pool.json", pool)])
    with pytest.raises(ValueError, match="differ in"):    # dev (v0.2) and test (1.0) files are different settings
        er.ensemble([INPUTS[0], INPUTS[3]])
    with pytest.raises(ValueError, match="at least two"):
        er.ensemble([a_path])


def test_the_ensemble_row_has_its_own_section_and_is_not_ranked():
    import json as _json
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parents[1]
    tables = _json.loads((root / "benchmarks" / "leaderboard_tables.json").read_text(encoding="utf-8"))["tables"]
    assert not any("nsemble" in r["label"] for r in tables["mixed-v1"]["rows"])   # single models only
    ens = tables["mixed-v1-ensemble"]
    models = [r for r in ens["rows"] if "oracle" not in r["label"].lower()]   # the oracle rows are references
    assert len(models) == 1 and models[0]["label"].startswith("Ensemble of 3 training seeds")
    assert ens["columns"] == tables["mixed-v1"]["columns"] and not any("rank" in c.get("text", "") for c in ens["columns"])
    page = (root / "benchmarks" / "LEADERBOARD.md").read_text(encoding="utf-8")
    assert "### Ensemble of 3 training seeds (not ranked against the single models above)" in page


def test_regeneration_check_does_not_depend_on_the_checkout_commit(monkeypatch):
    """The comparison above must hold on a checkout at another commit (CI runners, forks)."""
    monkeypatch.setattr(er, "_git_commit", lambda: "0" * 40)
    name, files = next(iter(er.HEADLINE.items()))
    fresh = er.ensemble([er.RESULTS / f for f in files],
                        "World Model v0, GPU, large dynamics, random + 20% expert data, ensemble of 3 seeds")
    stored = json.loads((er.RESULTS / "analysis" / name).read_text())
    assert fresh["summary"]["git_commit"] != stored["summary"]["git_commit"]
    assert _comparable(stored) == pytest.approx(_comparable(json.loads(json.dumps(fresh))))
