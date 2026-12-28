# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Cross-embodiment check (issue #427): the same pool on pusher-only and SO-ARM100 Push-T, on a tiny pool."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cross_embodiment", ROOT / "benchmarks" / "cross_embodiment.py")
ce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ce)

ARGS = ["--world-model", "oracle", "--expert-eps", "0", "0.5", "--seeds", "2", "--horizon", "12", "--bootstrap", "0",
        "--quiet"]


def test_tiny_pool_on_both_embodiments_and_rerun(tmp_path):
    out = tmp_path / "ce"
    assert ce.main([*ARGS, "--out-dir", str(out)]) == 0
    cmp = json.loads((out / "cross_embodiment.json").read_text())
    assert cmp["base_env_id"] == "ModoPushT-v0" and set(cmp["envs"]) == set(ce.ENVS)
    assert len(cmp["policies"]) == 4                       # expert at two noise levels, random, hold
    base = cmp["envs"]["ModoPushT-v0"]["physics_vs_base"]
    assert base["spearman"] == pytest.approx(1.0) and base["rank_moves"] == {}
    arm = cmp["envs"]["ModoArmPushT-v0"]
    assert -1.0 <= arm["physics_vs_base"]["spearman"] <= 1.0
    assert set(arm["physics_vs_base"]["mean_coverage"]) == set(cmp["policies"])
    assert arm["env_id"] == "ModoArmPushT-v0" and "verdicts" in arm["world_model"]
    for env in ce.ENVS:
        res = json.loads((out / f"{env}.json").read_text())
        assert res["summary"]["env_id"] == env and res["summary"]["seeds"] == 2
    stamp = (out / "ModoArmPushT-v0.json").stat().st_mtime_ns
    assert ce.main([*ARGS, "--out-dir", str(out)]) == 0      # results exist: reused, not rerun
    assert (out / "ModoArmPushT-v0.json").stat().st_mtime_ns == stamp


def test_needs_three_policies(tmp_path):
    with pytest.raises(SystemExit):
        ce.main(["--world-model", "oracle", "--expert-eps", "0", "--no-references", "--out-dir", str(tmp_path)])
