# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Validation loss vs evaluator quality (issue #457) on synthetic inputs, and the committed outputs."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("val_loss_vs_fidelity", ROOT / "benchmarks" / "val_loss_vs_fidelity.py")
vl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vl)


def _rows(spearman, err):
    return [{"model": f"m{i}", "expert_share": 0.1 * (i // 2 + 1), "spearman": s, "mmrv": 1 - s,
             "mean_abs_gap": 1 - s, "val_err_cm": {str(h): e for h in vl.HORIZONS}}
            for i, (s, e) in enumerate(zip(spearman, err))]


def test_sign_positive_when_lower_error_means_better_evaluator():
    err = np.linspace(0.1, 1.0, 10)
    rows = _rows(spearman=1 - err, err=err)
    out = vl.analyse(rows, resamples=200)
    for h in map(str, vl.HORIZONS):
        for m in vl.METRICS:
            assert out[h][m]["rho"] == pytest.approx(1.0)
            assert out[h][m]["ci95"][0] == pytest.approx(1.0)


def test_sign_negative_when_lower_error_means_worse_evaluator():
    err = np.linspace(0.1, 1.0, 10)
    out = vl.analyse(_rows(spearman=err, err=err), resamples=200)
    assert out["10"]["spearman"]["rho"] == pytest.approx(-1.0)
    assert out["10"]["mmrv"]["rho"] == pytest.approx(-1.0)


def test_within_share_pick_and_ties():
    rows = _rows(spearman=[0.9, 0.8, 0.7, 0.7], err=[0.1, 0.2, 0.3, 0.1])
    ws = vl.within_share(rows)
    assert [w["picked_by_val_err"] for w in ws] == ["m0", "m3"]
    assert [w["picked_is_best"] for w in ws] == [True, True]
    assert [w["best_is_tied"] for w in ws] == [False, True]


def test_committed_outputs_are_up_to_date():
    assert vl.main(["--check"]) == 0
