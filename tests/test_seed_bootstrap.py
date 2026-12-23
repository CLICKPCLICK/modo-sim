import numpy as np
import pytest

from modo_sim.bench.seeds import seed_bootstrap


def _result(G, W, names=None):
    names = names or [f"p{i}" for i in range(len(G))]
    return {"policies": [{"policy": n, "gt_final_coverage_per_seed": list(g), "wm_final_coverage_per_seed": list(w)}
                         for n, g, w in zip(names, G, W)]}


def _synthetic(rng, model_bias_sd, n_pol=8, n_starts=40, noise=0.02):
    true = np.linspace(0.1, 0.9, n_pol)
    G = np.clip(true[:, None] + rng.normal(0, noise, (n_pol, n_starts)), 0, 1)
    # each model has its own per-policy errors: seed variance
    W = np.clip(G + rng.normal(0, model_bias_sd, (n_pol, 1)) + rng.normal(0, noise, (n_pol, n_starts)), 0, 1)
    return _result(G, W)


def test_seed_variance_widens_the_interval():
    rng = np.random.default_rng(0)
    calm = [_synthetic(rng, 0.0) for _ in range(5)]
    noisy = [_synthetic(rng, 0.25) for _ in range(5)]
    a = seed_bootstrap(calm, n_boot=400)
    b = seed_bootstrap(noisy, n_boot=400)
    width = lambda r: r["ci"]["spearman"][1] - r["ci"]["spearman"][0]  # noqa: E731
    assert width(b) > 3 * width(a)
    assert b["seed_sd"]["spearman"] > a["seed_sd"]["spearman"]
    assert a["point"]["spearman"] > 0.95


def test_point_is_mean_of_per_model_scores():
    rng = np.random.default_rng(1)
    res = [_synthetic(rng, 0.1) for _ in range(3)]
    r = seed_bootstrap(res, n_boot=50)
    assert r["point"]["spearman"] == pytest.approx(np.mean([p["spearman"] for p in r["per_model"]]))
    assert r["n_models"] == 3 and r["n_policies"] == 8 and r["n_starts"] == 40


def test_single_model_has_no_seed_sd():
    rng = np.random.default_rng(2)
    r = seed_bootstrap([_synthetic(rng, 0.1)], n_boot=50)
    assert r["seed_sd"]["spearman"] is None and r["ci"]["spearman"] is not None


def test_undefined_resamples_are_counted():
    G = [[0.5, 0.5], [0.5, 0.5], [0.2, 0.9]]  # some start-state draws make every policy tie in physics
    W = [[0.4, 0.6], [0.3, 0.7], [0.2, 0.8]]
    r = seed_bootstrap([_result(G, W)], n_boot=300)
    assert r["n_dropped"]["spearman"] > 0
    assert r["n_dropped"]["mean_abs_gap"] == 0


def test_mismatched_policies_raise():
    rng = np.random.default_rng(3)
    a = _synthetic(rng, 0.1)
    b = _synthetic(rng, 0.1)
    b["policies"] = b["policies"][::-1]
    with pytest.raises(ValueError):
        seed_bootstrap([a, b], n_boot=10)
