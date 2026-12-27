# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""PEE and oracle-PEE columns of the leaderboard generator, on a small fixture (issue #232)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_leaderboard_pee", ROOT / "scripts" / "make_leaderboard.py")
ml = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ml)


def _result(path: Path, per_seed: bool, core: dict | None = None) -> None:
    pols = []
    for i, name in enumerate(["expert_eps0", "expert_eps0.5", "dp_a", "random", "hold"]):
        p = {"policy": name, "gt_final_coverage": 0.9 - 0.1 * i, "wm_final_coverage": 0.85 - 0.1 * i}
        if per_seed:
            p["gt_final_coverage_per_seed"] = [0.9 - 0.1 * i] * 8
            p["wm_final_coverage_per_seed"] = [0.85 - 0.1 * i] * 8
        pols.append(p)
    doc = {"policies": pols}
    if core is not None:
        doc["summary"] = {"core": {"physics_episode_equivalent": core}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


@pytest.fixture()
def results(tmp_path, monkeypatch):
    res = tmp_path / "results"
    _result(res / "t" / "oracle.json", True)
    _result(res / "t" / "wm_s0.json", True)
    _result(res / "t" / "wm_s1.json", True)
    _result(res / "t" / "new.json", True, {"pee": None, "pee_lower_bound": 4})
    _result(res / "t" / "old.json", False)
    (res / "analysis").mkdir()
    (res / "analysis" / "physics_episode_equivalent.json").write_text(json.dumps({"files": {
        "t/oracle.json": {"pee": 4, "pee_lower_bound": 4}, "t/wm_s0.json": {"pee": 2, "pee_lower_bound": 4},
        "t/wm_s1.json": {"pee": 3, "pee_lower_bound": 4}}}))
    monkeypatch.setattr(ml, "RESULTS", res)
    monkeypatch.setattr(ml, "PEE_FILE", res / "analysis" / "physics_episode_equivalent.json")
    ml._pee_analysis.cache_clear()
    yield res
    ml._pee_analysis.cache_clear()


def _table(rows, **extra):
    return {"columns": [{"title": "World model", "text": "label"}, {"title": "Spearman", "metric": "spearman"},
                        {"title": "PEE", "metric": "pee"}, {"title": "Oracle PEE", "metric": "oracle_pee"}],
            "rows": rows, **extra}


def _cells(md: str) -> list[list[str]]:
    return [[c.strip() for c in line.strip().strip("|").split("|")] for line in md.strip().splitlines()[2:]]


def test_generator_fills_the_pee_columns(results):
    md = ml.render_table(_table([
        {"label": "Physics oracle", "files": ["t/oracle.json"]},
        {"label": "Model, 2 seeds", "files": ["t/wm_s0.json", "t/wm_s1.json"]},
        {"label": "Newer file", "files": ["t/new.json"]},
        {"label": "No per-seed data", "files": ["t/old.json"]},
        {"label": "Multi-model file", "files": [{"file": "t/oracle.json", "key": "x"}]},
    ]))
    rows = _cells(md)
    assert [r[2] for r in rows] == ["4", "2 / 3", ">4", ml.DASH, ml.DASH]
    assert all(r[3] == "4" for r in rows)                 # the oracle's PEE on the same pool, in every row
    assert rows[0][1] == "1.00"                           # Spearman is unchanged


def test_oracle_row_can_be_named_and_missing_oracle_gives_a_dash(results):
    rows = [{"label": "A", "files": ["t/wm_s0.json"]}, {"label": "B", "files": ["t/wm_s1.json"]}]
    assert {r[3] for r in _cells(ml.render_table(_table(rows)))} == {ml.DASH}
    assert {r[3] for r in _cells(ml.render_table(_table(rows, oracle_row=1)))} == {"3"}


def test_committed_tables_show_a_pee_wherever_scores_per_start_state_exist():
    tables = json.loads(ml.CONFIG.read_text(encoding="utf-8"))["tables"]
    for cfg in tables.values():
        assert "pee" in [c.get("metric") for c in cfg["columns"]]
        for row in cfg["rows"]:
            for f in row["files"]:
                scores = ml.load_scores(f)
                if all(s.get("gt_seeds") is not None for s in scores):
                    assert ml.file_pee(f) is not None, (row["label"], f)


def test_pee_cells_show_the_interval_and_censoring():
    assert ml.fmt_one_pee({"pee": 10, "pee_lower_bound": 15, "pee_ci95": [2, None]}) == "10 [2, >15]"
    assert ml.fmt_one_pee({"pee": None, "pee_lower_bound": 15, "pee_ci95": [9, None]}) == ">15 [9, >15]"
    assert ml.fmt_one_pee({"pee": 3, "pee_lower_bound": 15, "pee_ci95": [1, 6]}) == "3 [1, 6]"
    assert ml.fmt_one_pee({"pee": 3, "pee_lower_bound": 15}) == "3"            # files without intervals
    assert ml.fmt_pee([None, {"pee": 3, "pee_lower_bound": 4, "pee_ci95": [1, None]}]) == f"{ml.DASH} / 3 [1, >4]"
