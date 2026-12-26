# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""benchmarks/perf.py writes a speed record with the machine it ran on (audit P2-13)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "perf.py"
_spec = importlib.util.spec_from_file_location("modo_perf", _PATH)
perf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(perf)


def test_quick_record_has_timings_and_machine(tmp_path):
    out = tmp_path / "perf.json"
    assert perf.main(["--quick", "--modes", "state", "expert", "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    for key in ("cpu", "logical_cores", "os", "python", "mujoco", "modo_version", "git_commit"):
        assert key in rec["machine"]
    for mode in ("state", "expert"):
        r = rec["results"][mode]
        assert r["median"] > 0 and r["repeats"] == len(r["values"]) and r["steps_per_repeat"] > 0
    assert rec["quick"] is True
