# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The leaderboard's real-evidence column (issue #413) comes from committed real result files only."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_leaderboard_real", ROOT / "scripts" / "make_leaderboard.py")
lb = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(lb)
TRACK = "real/real_pusht_track_heldout_kit_kaggle_run102c.json"


def test_dash_without_real_files():
    assert lb.real_cell([]) == lb.DASH


def test_track_cell_reads_the_file():
    doc = json.loads((lb.RESULTS / TRACK).read_text(encoding="utf-8"))
    e = doc["summary"]["horizons"]["1s"]["world_model"]
    cell = lb.real_cell([TRACK])
    assert f"{e['pos_cm_median']:.2f}" in cell and "held-out real Push-T" in cell
    ref = doc["summary"]["horizons"]["1s"]["ref_default"]
    assert f"{ref['pos_cm_median']:.2f}" in lb.real_cell([{"file": TRACK, "entry": "ref_default"}])


def test_real_ranking_file(tmp_path, monkeypatch):
    from modo_sim.bench.real_results import build

    doc = build({"a": ([0.9, 0.8], [0.7, 0.9]), "b": ([0.1, 0.2], [0.3, 0.1]), "c": ([0.5, 0.4], [0.6, 0.5])},
                {p: [{"start_pose_id": i, "video": "v.mp4", "tracker": "t"} for i in ("s0", "s1")] for p in "abc"},
                ["s0", "s1"], world_model="wm")
    (tmp_path / "r.json").write_text(json.dumps(doc))
    monkeypatch.setattr(lb, "RESULTS", tmp_path)
    assert lb.real_cell(["r.json"]) == f"real ranking, Spearman: {doc['summary']['spearman']:.2f} (2 real start poses)"


def test_every_table_has_the_column_and_files_exist():
    tables = json.loads(lb.CONFIG.read_text(encoding="utf-8"))["tables"]
    for name, t in tables.items():
        assert any(c.get("metric") == "real" for c in t["columns"]), name
        for row in t["rows"]:
            for f in row.get("real", []):
                assert (lb.RESULTS / (f if isinstance(f, str) else f["file"])).is_file()


def test_committed_pages_are_regenerated():
    for script in ("make_leaderboard.py", "make_static_leaderboard.py"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--check"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
