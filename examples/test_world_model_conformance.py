# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Conformance tests for a world-model adapter: copy this file into your own repository's tests.

It runs the same checks as ``modo-eval check`` (``modo_sim.bench.check``) and fails with the checker's own
message, so a broken adapter is caught in your CI before a long benchmark run. Point it at your model with
the ``MODO_WM_SPEC`` environment variable (any ``--world-model`` form, for example
``my_package.my_module:MyWorldModel``), or edit ``DEFAULT_SPEC`` below:

    MODO_WM_SPEC=my_package.my_module:MyWorldModel pytest test_world_model_conformance.py

What is checked (hard checks fail the test, soft checks only warn):

* the model loads, has an integer ``context`` and a bool ``privileged`` (and ``predicts_velocity``, if set);
* ``reset`` returns ``(context, 6)`` poses and ``step`` returns 6 finite numbers with a unit-length yaw;
* hard: a native ``reset_batch``/``step_batch`` agrees with the single-episode interface;
* hard, only with ``predicts_velocity``: ``velocity()`` gives 5 finite numbers per step;
* soft: the same reset and actions give the same poses (determinism), and the poses respond to actions.
"""

from __future__ import annotations

import os

import pytest

from modo_sim.bench.check import check

DEFAULT_SPEC = "frozen"   # replace with your model, e.g. "my_package.my_module:MyWorldModel"
SPEC = os.environ.get("MODO_WM_SPEC", DEFAULT_SPEC)
ENV_ID = os.environ.get("MODO_WM_ENV", "ModoPushT-v0")


@pytest.fixture(scope="module")
def report() -> dict:
    return check(SPEC, env_id=ENV_ID, episodes=2, steps=20)


def test_loads_and_meets_the_api(report):
    assert not report["errors"], "; ".join(report["errors"])
    assert report["ok"]


def test_hard_checks_pass(report):
    failed = {n: c["reason"] for n, c in report.get("checks", {}).items()
              if c["ok"] is False and n in ("batch_parity", "model_velocity")}
    assert not failed, failed


def test_soft_checks(report):
    for name in ("determinism", "action_response"):
        c = report.get("checks", {}).get(name)
        if c is not None and c["ok"] is False:
            pytest.xfail(f"{name}: {c['reason']} (a warning, not a failure)")


def test_speed_is_reported(report):
    assert report.get("step_ms") is not None and report["step_ms"] > 0
