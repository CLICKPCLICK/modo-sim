# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Tests for the environment record in result summaries (issue #262)."""

from __future__ import annotations

import json
import platform

import numpy as np

from modo_sim.bench import environment as env_mod
from modo_sim.bench.environment import environment

KEYS = {"python", "numpy", "torch", "mujoco", "gymnasium", "os", "machine", "cpu", "gpu"}


def test_record_fields_and_versions():
    e = environment()
    assert set(e) == KEYS
    assert e["python"] == platform.python_version()
    assert e["numpy"] == np.__version__
    import mujoco

    assert e["mujoco"] == mujoco.__version__
    json.dumps(e)  # JSON-safe


def test_missing_pieces_fall_back_to_none(monkeypatch):
    assert env_mod._version("a_module_that_does_not_exist_xyz") is None
    monkeypatch.setattr(env_mod, "gpu_name", lambda: None)
    monkeypatch.setattr(env_mod, "cpu_model", lambda: None)
    e = environment()
    assert e["gpu"] is None and e["cpu"] is None


def test_run_benchmark_summary_has_the_new_key_only(tmp_path):
    from modo_sim.bench.fidelity import run_benchmark

    res = run_benchmark("frozen", expert_eps=(0.0,), seeds=1, horizon=10, bootstrap=0)
    s = res["summary"]
    assert set(s["environment"]) == KEYS
    # the existing version fields are still written as before
    assert s["torch_version"] and s["mujoco_version"] == s["environment"]["mujoco"]
