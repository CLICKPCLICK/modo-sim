# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

import pytest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pva", ROOT / "benchmarks" / "plot_verdict_agreement.py")
pva = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pva)


def test_cells_and_table_follow_the_threshold(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    result = {"policies": [
        {"policy": "a", "gt_final_coverage_per_seed": [0.99, 0.2, 0.96, 0.5],
         "wm_final_coverage_per_seed": [0.97, 0.1, 0.5, 0.96]},
        {"policy": "b", "gt_success_per_seed": [1, 0, 1, 0], "wm_success_per_seed": [1, 0, 0, 0]},
    ]}
    names, grid = pva.verdict_grid(result, 0.95)
    assert names == ["a", "b"]
    assert grid[0].tolist() == [pva.BOTH_PASS, pva.BOTH_FAIL, pva.FALSE_FAIL, pva.FALSE_PASS]
    t = pva.agreement_table(names, grid)
    assert t[0]["agreement"] == 0.5 and t[0]["false_pass"] == 1 and t[0]["false_fail"] == 1
    assert t[1]["agreement"] == 0.75 and t[1]["false_fail"] == 1
    _, grid9 = pva.verdict_grid(result, 0.4)  # a lower threshold turns 0.5 into a pass
    assert grid9[0][2] == pva.BOTH_PASS and grid9[0][3] == pva.BOTH_PASS
    out = tmp_path / "v.png"
    pva.plot(names, grid, "test", out)
    assert out.stat().st_size > 1000 and np.all(np.isin(grid, list(pva.LABELS)))
