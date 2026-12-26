# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval --strict and summary.canonical (issue #379)."""
import copy
import json

import mujoco
import pytest

from modo_sim import cli
from modo_sim.bench import fidelity as fb
from modo_sim.bench.constants import BENCHMARK_MUJOCO, canonical_reasons

BASE = ["--world-model", "oracle", "--env-id", "ModoPushL-v0", "--track", "quick", "--skip-check"]


def test_canonical_reasons():
    assert canonical_reasons(BENCHMARK_MUJOCO) == []
    assert canonical_reasons("3.3.7")[0].startswith("MuJoCo 3.3.7 instead of the pinned")
    assert len(canonical_reasons("3.3.7", "1.1", "slippery", "controller")) == 4
    assert canonical_reasons(BENCHMARK_MUJOCO, protocol="v0.2") == ["protocol v0.2 instead of 1.0"]


@pytest.fixture(scope="module")
def canned():
    return fb.run_benchmark("oracle", expert_eps=[0.0, 0.5], seeds=2, horizon=8, bootstrap=0, env_id="ModoPushL-v0")


def test_strict_refuses_another_mujoco_before_any_work(monkeypatch, capsys):
    monkeypatch.setattr(mujoco, "__version__", "3.3.7")
    monkeypatch.setattr(fb, "run_benchmark", lambda *a, **k: pytest.fail("strict mode must not run the benchmark"))
    assert cli.main(BASE + ["--strict"]) == 2
    err = capsys.readouterr().err
    assert "MuJoCo 3.3.7 is installed" in err and BENCHMARK_MUJOCO in err and "without --strict" in err


def test_default_still_runs_and_records_canonical(canned, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fb, "run_benchmark", lambda *a, **k: copy.deepcopy(canned))
    monkeypatch.setattr(mujoco, "__version__", "3.3.7")
    assert cli.main(BASE + ["--out", str(tmp_path / "a.json")]) == 0                 # warns, does not refuse
    s = json.loads((tmp_path / "a.json").read_text())["summary"]
    assert s["canonical"] is False and s["canonical_reasons"][0].startswith("MuJoCo 3.3.7")
    assert "Not a canonical result" in capsys.readouterr().out
    monkeypatch.setattr(mujoco, "__version__", BENCHMARK_MUJOCO)
    assert cli.main(BASE + ["--strict", "--out", str(tmp_path / "b.json")]) == 0     # strict passes on the pin
    s = json.loads((tmp_path / "b.json").read_text())["summary"]
    assert s["canonical"] is True and "canonical_reasons" not in s
    assert "Not a canonical result" not in capsys.readouterr().out
