# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Every committed figure has an entry in docs/figures.json: a script and committed inputs, or a reason (issue #485)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_figures as cf  # noqa: E402


def test_registry_is_complete_and_consistent():
    assert cf.problems(cf.load_registry(), cf.committed_figures()) == []


def test_a_figure_without_a_script_fails():
    reg = cf.load_registry()
    figs = cf.committed_figures() + ["docs/assets/new_plot.png"]
    assert any("new_plot.png: no entry" in p for p in cf.problems(reg, figs))


def test_a_data_figure_needs_an_existing_script_and_inputs():
    reg = {"docs/assets/friction_directions.png": {"kind": "data", "script": "scripts/missing.py",
                                                    "inputs": ["research/results/none_*.json"], "command": None}}
    probs = cf.problems(reg, ["docs/assets/friction_directions.png"])
    assert any("without an existing script" in p for p in probs)
    assert any("not found" in p for p in probs)


def test_gaps_name_an_issue_and_illustrations_a_reason():
    reg = {"docs/assets/friction_directions.png": {"kind": "gap"},
           "docs/assets/modo_four_tasks.gif": {"kind": "illustration"}}
    probs = cf.problems(reg, list(reg))
    assert any("open issue" in p for p in probs) and any("note" in p for p in probs)
