# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Draft Protocol 1.1 (issue #250): opt-in, records its version, fixes the velocity channel, leaves 1.0 alone."""

from __future__ import annotations

import pytest

from modo_sim.bench.constants import PROTOCOL_VELOCITY, PROTOCOL_VERSION, PROTOCOLS
from modo_sim.bench.fidelity import run_benchmark
from modo_sim.cli import main as cli_main

KW = dict(expert_eps=(0.0,), seeds=2, horizon=12, bootstrap=0)


def test_constants():
    assert PROTOCOLS["1.1"] == PROTOCOLS["1.0"]            # the same rollouts
    assert PROTOCOL_VERSION["1.1"] == "1.1-draft" and PROTOCOL_VERSION["1.0"] == "1.0"
    assert PROTOCOL_VELOCITY == {"1.1": "controller"}


def test_11_records_its_version_and_uses_the_controller_channel():
    s = run_benchmark("oracle", protocol="1.1", **KW)["summary"]
    assert s["protocol"] == "1.1" and s["protocol_version"] == "1.1-draft" and s["velocity"] == "controller"
    assert s["world_model"].endswith("+controller_velocity")
    ref = run_benchmark("oracle", protocol="1.0", velocity="controller", **KW)
    assert ref["policies"][0]["wm_final_coverage_per_seed"] == \
        run_benchmark("oracle", protocol="1.1", **KW)["policies"][0]["wm_final_coverage_per_seed"]


def test_10_results_are_unchanged():
    s = run_benchmark("oracle", protocol="1.0", **KW)["summary"]
    assert s["protocol_version"] == "1.0" and "velocity" not in s and not s["world_model"].endswith("_velocity")


def test_11_refuses_another_velocity_channel():
    with pytest.raises(ValueError, match="fixes the policy velocity channel"):
        run_benchmark("oracle", protocol="1.1", velocity="learned", **KW)
    with pytest.raises(SystemExit):
        cli_main(["--world-model", "oracle", "--protocol", "1.1", "--velocity", "kalman", "--dry-run"])


def test_verify_knows_the_draft_version():
    from modo_sim.bench.verify import check

    res = run_benchmark("oracle", protocol="1.1", **KW)
    assert check(res)[0] == "OK", check(res)
