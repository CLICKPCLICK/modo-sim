# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Chaos map for more tasks (issue #416): a 2-seed run per task, any policy kind, and parts merged."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from modo_sim.bench.metrics import success_coverage

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("chaos_map_tasks", ROOT / "benchmarks" / "chaos_map.py")
chaos = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chaos)

TASKS = {"ModoPushL-v0": "chase:0", "ModoPushU-v0": "chase:0", "ModoPushTPosts-v0": "chase:0",
         "ModoInsert-v0": "insertctl:0"}


@pytest.mark.parametrize("env_id", sorted(TASKS))
def test_two_seed_run_per_task(tmp_path, env_id):
    out = tmp_path / "chaos.json"
    chaos.main(["--env-id", env_id, "--spec", TASKS[env_id], "--spec", "hold", "--seeds", "2", "--horizon", "15",
                "--copies", "1", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["env_id"] == env_id and res["success_coverage"] == success_coverage(env_id)
    assert [len(r["per_seed"]) for r in res["policies"]] == [2, 2]
    assert all(len(s["coverage"]) == 2 for r in res["policies"] for s in r["per_seed"])
    assert res["specs"][1] == ["hold"]


def test_spec_parsing_and_ranges():
    assert chaos.parse_spec("insertctl:0.5") == ("insertctl", 0.5)
    assert chaos.parse_spec("sched:burst,1") == ("sched", "burst", 1.0)
    assert chaos.parse_spec("random") == ("random",)
    assert chaos.part_ranges(200_000, 5, 2) == [(200_000, 2), (200_002, 3)]
    with pytest.raises(ValueError):
        chaos.part_ranges(0, 2, 3)


def test_parts_are_kept_and_merged(tmp_path):
    out = tmp_path / "chaos.json"
    args = ["--env-id", "ModoInsert-v0", "--spec", "insertctl:0", "--seeds", "3", "--horizon", "10", "--copies", "1",
            "--parts", "2", "--out", str(out)]
    chaos.main(args)
    parts = sorted(tmp_path.glob("chaos.json.part*.json"))
    assert len(parts) == 2
    merged = json.loads(out.read_text())
    assert merged["env_id"] == "ModoInsert-v0" and merged["policies"][0]["seeds"] == 3
    assert merged["success_coverage"] == success_coverage("ModoInsert-v0")
    stamp = parts[0].stat().st_mtime_ns
    chaos.main(args)                                     # finished parts are not rerun
    assert parts[0].stat().st_mtime_ns == stamp
    single = tmp_path / "single.json"
    chaos.main([*args[:-4], "--out", str(single)])
    one = json.loads(single.read_text())["policies"][0]["per_seed"]
    assert [s["coverage"] for s in one] == [s["coverage"] for s in merged["policies"][0]["per_seed"]]
