# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The result diff keeps score comparisons readable and flags incompatible inputs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "diff_results.py"
_SPEC = importlib.util.spec_from_file_location("diff_results", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
diff_results = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(diff_results)


def _write(path: Path, policies: list[dict], summary: dict | None = None) -> Path:
    path.write_text(json.dumps({"summary": summary or {}, "policies": policies}), encoding="utf-8")
    return path


def _row(name: str, gt: list[float], wm: list[float]) -> dict:
    return {"policy": name, "gt_final_coverage_per_seed": gt, "wm_final_coverage_per_seed": wm}


def test_matching_files_show_summary_and_per_policy_differences(tmp_path: Path) -> None:
    a = _write(tmp_path / "a.json", [_row("expert", [0.4, 0.6], [0.3, 0.5])],
               {"spearman": 0.7, "core": {"mmrv": 0.3}})
    b = _write(tmp_path / "b.json", [_row("expert", [0.4, 0.6], [0.5, 0.7])],
               {"spearman": 0.9, "core": {"mmrv": 0.1}})

    report = diff_results.compare(diff_results.load_result(a), diff_results.load_result(b))

    assert "spearman" in report and "0.7000" in report and "0.9000" in report
    assert "core.mmrv" in report
    assert "Per-policy mean coverage" in report and "expert" in report
    assert "Warnings" not in report


def test_mismatched_policy_pool_and_start_states_are_warned(tmp_path: Path) -> None:
    a = _write(tmp_path / "a.json", [_row("expert", [0.4, 0.6], [0.3, 0.5]),
                                      _row("random", [0.1, 0.2], [0.1, 0.2])])
    b = _write(tmp_path / "b.json", [_row("expert", [0.4, 0.7, 0.5], [0.5, 0.7, 0.5]),
                                      _row("hold", [0.1, 0.2, 0.3], [0.1, 0.2, 0.3])])

    report = diff_results.compare(diff_results.load_result(a), diff_results.load_result(b))

    assert "policy pools differ" in report
    assert "start-state counts differ" in report


def test_duplicate_policy_names_are_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "duplicate.json", [_row("expert", [0.1], [0.1]),
                                                  _row("expert", [0.2], [0.2])])

    with pytest.raises(ValueError, match="policy names must be unique"):
        diff_results.load_result(path)


_RESULTS = Path(__file__).resolve().parents[1] / "research" / "results"


@pytest.mark.parametrize("name", [
    # a pick-place result: not a push-task protocol, so modo_sim.results does not read it
    "pick_place/fidelity_pp_mix20_s0_v1_80seeds_kaggle_run76.json",
    # an older file whose policy rows have no final coverages
    "push_t/kaggle_run1_gpu.json",
])
def test_files_the_typed_loader_does_not_read_still_compare(name: str) -> None:
    path = _RESULTS / name
    data = diff_results.load_result(path)
    assert data["policies"]
    report = diff_results.compare(data, diff_results.load_result(path))
    assert "spearman" in report


def test_every_committed_result_file_loads() -> None:
    files = [p for p in sorted(_RESULTS.rglob("*.json"))
             if isinstance(d := json.loads(p.read_text(encoding="utf-8")), dict)
             and isinstance(d.get("summary"), dict) and isinstance(d.get("policies"), list)]
    assert files
    for path in files:
        diff_results.load_result(path)
