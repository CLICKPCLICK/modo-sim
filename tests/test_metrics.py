# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Properties of the NumPy-only metrics module (modo_sim.bench.metrics)."""

import subprocess
import sys

import numpy as np
import pytest

from modo_sim.bench import metrics as m


def test_imports_without_torch_gymnasium_or_mujoco():
    code = ("import sys\n"
            "for name in ('torch', 'gymnasium', 'mujoco'): sys.modules[name] = None\n"
            "import importlib.util, pathlib\n"
            "import modo_sim.bench.metrics as mm\n"
            "assert mm.spearman([1, 2, 3], [1, 2, 3]) == 1.0\n")
    # modo_sim/__init__ registers the environments (needs gymnasium), so load the file on its own
    code = code.replace("import modo_sim.bench.metrics as mm",
                        "spec = importlib.util.spec_from_file_location('mm', pathlib.Path(%r))\n"
                        "mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)" % m.__file__)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_fidelity_reexports_the_same_functions():
    from modo_sim.bench import fidelity

    for name in ("spearman", "pearson", "kendall_tau_b", "auroc", "pairwise_agreement", "mmrv", "SUCCESS_COVERAGE"):
        assert getattr(fidelity, name) is getattr(m, name)


def test_relabelling_invariance_and_reversal():
    rng = np.random.default_rng(0)
    t, p = rng.random(9), rng.random(9)
    perm = rng.permutation(9)
    assert m.spearman(t, p) == pytest.approx(m.spearman(t[perm], p[perm]))
    assert m.mmrv(list(t), list(p)) == pytest.approx(m.mmrv(list(t[perm]), list(p[perm])))
    assert m.spearman(t, -t) == pytest.approx(-1.0)


def test_mmrv_zero_exactly_when_order_is_perfect():
    t = [0.1, 0.4, 0.6, 0.9]
    assert m.mmrv(t, [1, 2, 3, 4]) == 0.0
    assert m.mmrv(t, [1, 3, 2, 4]) > 0.0


def test_core_metrics_drop_the_anchors():
    rows = [{"policy": n, "gt_final_coverage": g, "wm_final_coverage": w} for n, g, w in [
        ("random", 0.13, 0.12), ("hold", 0.13, 0.13), ("a", 0.5, 0.6), ("b", 0.6, 0.5), ("c", 0.9, 0.9)]]
    c = m.core_metrics(rows)
    assert c["n_policies"] == 3 and c["excluded"] == ["random", "hold"]
    assert c["spearman"] == pytest.approx(m.spearman([0.5, 0.6, 0.9], [0.6, 0.5, 0.9]))
    assert np.isnan(m.core_metrics(rows[:4])["spearman"])  # only two non-anchor policies left


def test_p_better_is_half_for_identical_models_and_high_for_a_better_one():
    rng = np.random.default_rng(1)
    gt = np.linspace(0.1, 0.9, 8)[:, None] + 0.05 * rng.standard_normal((8, 40))
    same = m.p_better(gt, gt, gt, n_boot=200)
    assert same["p"] == pytest.approx(0.5)
    noisy = gt + 0.4 * rng.standard_normal(gt.shape)
    assert m.p_better(gt, gt, noisy, n_boot=200)["p"] > 0.9
    with pytest.raises(ValueError):
        m.p_better(gt, gt[:, :3], gt)
