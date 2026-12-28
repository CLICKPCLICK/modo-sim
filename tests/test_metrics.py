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


@pytest.mark.parametrize("pred, correlation, agreement, violation", [
    ([1, 2], 1, 1, 0),
    ([2, 1], -1, 0, 0.5),
    ([1, 1], np.nan, 0, 0.25),
])
def test_two_policies(pred, correlation, agreement, violation):
    true = [0.25, 0.75]
    for metric in (m.spearman, m.kendall_tau_b):
        assert metric(true, pred) == pytest.approx(correlation, nan_ok=True)
    assert m.pairwise_agreement(true, pred) == agreement
    # A reversal penalises both policies by the gap. A predicted tie penalises only the worse one.
    assert m.mmrv(true, pred) == violation


def test_pairwise_agreement_excludes_the_only_pair_at_tolerance():
    true, pred = [0.25, 0.75], [2, 1]
    assert np.isnan(m.pairwise_agreement(true, pred, tol=0.5))
    assert m.pairwise_agreement(true, pred, tol=0.49) == 0


def test_two_policies_tied_in_both_rankings():
    true, pred = [0.5, 0.5], [1, 1]
    for metric in (m.spearman, m.kendall_tau_b, m.pairwise_agreement):
        assert np.isnan(metric(true, pred))
    assert m.mmrv(true, pred) == 0.0


def test_core_metrics_drop_the_anchors():
    rows = [{"policy": n, "gt_final_coverage": g, "wm_final_coverage": w} for n, g, w in [
        ("random", 0.13, 0.12), ("hold", 0.13, 0.13), ("a", 0.5, 0.6), ("b", 0.6, 0.5), ("c", 0.9, 0.9)]]
    c = m.core_metrics(rows)
    assert c["n_policies"] == 3 and c["excluded"] == ["random", "hold"]
    assert c["spearman"] == pytest.approx(m.spearman([0.5, 0.6, 0.9], [0.6, 0.5, 0.9]))


@pytest.mark.parametrize("n", [0, 1, 2])
def test_core_metrics_require_three_non_anchor_policies(n):
    rows = [{"policy": name, "gt_final_coverage": i, "wm_final_coverage": i}
            for i, name in enumerate(["random", "hold", "a", "b"][:2 + n])]
    small = m.core_metrics(rows)
    assert small["n_policies"] == n
    for name in ("spearman", "kendall_tau_b", "pairwise_agreement", "mmrv"):
        assert np.isnan(small[name])


def test_p_better_is_half_for_identical_models_and_high_for_a_better_one():
    rng = np.random.default_rng(1)
    gt = np.linspace(0.1, 0.9, 8)[:, None] + 0.05 * rng.standard_normal((8, 40))
    same = m.p_better(gt, gt, gt, n_boot=200)
    assert same["p"] == pytest.approx(0.5)
    noisy = gt + 0.4 * rng.standard_normal(gt.shape)
    assert m.p_better(gt, gt, noisy, n_boot=200)["p"] > 0.9
    with pytest.raises(ValueError):
        m.p_better(gt, gt[:, :3], gt)


def test_physics_episode_equivalent_extremes():
    rng = np.random.default_rng(1)
    means = np.linspace(0.2, 0.8, 6)[:, None]
    gt = np.clip(means + 0.15 * rng.standard_normal((6, 40)), 0, 1)
    perfect = m.physics_episode_equivalent(gt, gt.copy(), n_rep=50)
    # imagined scores equal to physics on half B: as good as physics with all of B, so the PEE is reached
    assert perfect["wm_metric"] == pytest.approx(perfect["physics_curve"][-1])
    assert perfect["pee"] is not None and perfect["pee"] <= perfect["pee_lower_bound"]
    reversed_wm = m.physics_episode_equivalent(gt, gt[::-1].copy(), n_rep=50)
    assert reversed_wm["wm_metric"] < 0 and reversed_wm["pee"] == 1
    assert len(reversed_wm["physics_curve"]) == 20


def test_physics_episode_equivalent_biased_model_is_capped():
    rng = np.random.default_rng(2)
    means = np.linspace(0.3, 0.7, 6)[:, None]
    gt = np.clip(means + 0.2 * rng.standard_normal((6, 60)), 0, 1)
    biased = np.repeat(means[[0, 2, 1, 3, 5, 4]], 60, axis=1)  # noise-free but two pairs swapped
    r = m.physics_episode_equivalent(gt, biased, n_rep=60)
    assert r["pee"] is not None and r["pee"] < 30


def test_ppi_mean_unbiased_and_lambda():
    rng = np.random.default_rng(3)
    truth = rng.random(2000)
    wm = truth + 0.05 * rng.standard_normal(2000) + 0.1   # biased but well correlated
    idx = rng.choice(2000, 50, replace=False)
    r = m.ppi_mean(truth[idx], wm[idx], wm)
    assert abs(r["estimate"] - truth.mean()) < 0.03
    assert r["variance_ratio"] > 3 and 0.8 < r["lam"] <= 1.0
    noise = rng.random(2000)
    r0 = m.ppi_mean(truth[idx], noise[idx], noise)
    assert r0["lam"] < 0.5 and r0["variance_ratio"] < 1.3
    with pytest.raises(ValueError):
        m.ppi_mean([0.1], [0.1], [0.1, 0.2])


def test_pee_reports_its_uncertainty():
    rng = np.random.default_rng(3)
    quality = np.linspace(0.2, 0.9, 6)[:, None]
    gt = np.clip(quality + rng.normal(0, 0.2, (6, 40)), 0, 1)
    wm = np.clip(quality + 0.05 + rng.normal(0, 0.2, (6, 40)), 0, 1)
    r = m.physics_episode_equivalent(gt, wm, n_rep=80, n_boot=30, boot_rep=20)
    lo, hi = r["pee_ci95"]
    assert 0.0 <= r["crossing_probability"] <= 1.0
    assert lo is None or (1 <= lo <= r["pee_lower_bound"])
    assert "pee_ci95" not in m.physics_episode_equivalent(gt, wm, n_rep=20)   # off by default
    band_lo, band_hi = r["physics_curve_ci95"]
    assert len(band_lo) == len(r["physics_curve"]) and all(a <= b for a, b in zip(band_lo, band_hi))
    again = m.physics_episode_equivalent(gt, wm, n_rep=80, n_boot=30, boot_rep=20)
    assert again["pee"] == r["pee"] and again["pee_ci95"] == r["pee_ci95"]


def test_ppi_cross_fit_is_unbiased_and_its_interval_covers():
    """Simulation: cross-fitted lambda keeps the estimate unbiased and the bootstrap interval near 95%."""
    rng = np.random.default_rng(0)
    true_mean, errs, cover = 0.6, [], 0
    trials = 300
    for _ in range(trials):
        latent = rng.normal(0, 1, 400)
        gt_all = true_mean + 0.2 * latent + rng.normal(0, 0.1, 400)
        wm_all = 0.55 + 0.15 * latent + rng.normal(0, 0.1, 400)        # biased but correlated imagination
        idx = rng.choice(400, 40, replace=False)
        r = m.ppi_mean(gt_all[idx], wm_all[idx], wm_all, cross_fit=True, n_boot=200, seed=1)
        errs.append(r["estimate"] - true_mean)
        cover += r["ci95"][0] <= true_mean <= r["ci95"][1]
    se = np.std(errs) / np.sqrt(trials)
    assert abs(np.mean(errs)) < 3 * se + 0.005
    assert 0.88 <= cover / trials <= 0.99


def test_ppi_default_is_unchanged():
    g, w = np.array([0.1, 0.4, 0.5, 0.9]), np.array([0.2, 0.3, 0.6, 0.8])
    wa = np.array([0.2, 0.3, 0.6, 0.8, 0.5, 0.4])
    r = m.ppi_mean(g, w, wa)
    vw = np.var(w, ddof=1)
    lam = float(np.clip(np.cov(g, w)[0, 1] / vw, 0, 1))
    assert r["lam"] == pytest.approx(lam) and r["estimate"] == pytest.approx(lam * wa.mean() + np.mean(g - lam * w))
    assert r["cross_fit"] is False and "ci95" not in r
