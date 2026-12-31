import numpy as np
import pytest

from modo_sim.bench.seeds import check_paired, seed_bootstrap


def _result(G, W, names=None):
    names = names or [f"p{i}" for i in range(len(G))]
    return {"policies": [{"policy": n, "gt_final_coverage_per_seed": list(g), "wm_final_coverage_per_seed": list(w)}
                         for n, g, w in zip(names, G, W)]}


def _physics(n_pol=8, n_starts=40, noise=0.02):
    # one physics run shared by every world-model seed, as in a real paired run
    rng = np.random.default_rng(123)
    true = np.linspace(0.1, 0.9, n_pol)
    return np.clip(true[:, None] + rng.normal(0, noise, (n_pol, n_starts)), 0, 1)


def _synthetic(rng, model_bias_sd, n_pol=8, n_starts=40, noise=0.02):
    G = _physics(n_pol, n_starts, noise)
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


def _paired(summary_overrides=None, n=2):
    rng = np.random.default_rng(7)
    res = [_synthetic(rng, 0.1) for _ in range(n)]
    for r in res:
        r["summary"] = {"env_id": "ModoPushT-v0", "protocol": "1.0", "protocol_version": "1.0", "horizon": 150,
                        "split": "test", "first_seed": 900000, "seeds": 40, "mujoco_version": "4.2.0"}
    for k, v in (summary_overrides or {}).items():
        res[-1]["summary"][k] = v
    return res


def test_paired_run_passes_and_reports_what_it_checked():
    out = check_paired(_paired())
    assert {"env_id", "protocol", "split", "first_seed", "policies", "gt_final_coverage_per_seed"} <= set(out["checked"])
    assert "seed_list" in out["unchecked"]


@pytest.mark.parametrize("field,value", [("env_id", "ModoPushL-v0"), ("protocol", "matched"), ("horizon", 300),
                                         ("split", "dev"), ("first_seed", 0), ("mujoco_version", "3.3.0")])
def test_mismatched_run_identity_raises(field, value):
    with pytest.raises(ValueError, match=field):
        seed_bootstrap(_paired({field: value}), n_boot=10)


def test_field_recorded_in_only_some_results_raises():
    res = _paired()
    del res[0]["summary"]["split"]
    with pytest.raises(ValueError, match="split"):
        check_paired(res)


def test_different_ground_truth_raises():
    res = _paired()
    res[1]["policies"][0]["gt_final_coverage_per_seed"][3] += 0.1   # another start state or policy
    with pytest.raises(ValueError, match="ground-truth"):
        seed_bootstrap(res, n_boot=10)


def test_different_policy_checkpoints_raise():
    res = _paired()
    for r, h in zip(res, ("a" * 64, "b" * 64)):
        r["policies"][0]["policy_sha256"] = h
    with pytest.raises(ValueError, match="checkpoint"):
        check_paired(res)


def test_core_pool_drops_the_anchors():
    res = _paired()
    for r in res:
        r["policies"][0]["policy"] = "random"
        r["policies"][1]["policy"] = "hold"
    core = seed_bootstrap(res, n_boot=50, pool="core")
    assert core["n_policies"] == 6 and "random" not in core["policies"] and core["pool"] == "core"
    assert seed_bootstrap(res, n_boot=50)["n_policies"] == 8
    with pytest.raises(ValueError):
        seed_bootstrap(res, n_boot=10, pool="anchors")


def test_verdict_bootstrap_point_is_mean_of_per_model_kappa():
    from modo_sim.bench.seeds import verdict_seed_bootstrap
    from modo_sim.bench.verdicts import verdict_agreement

    res = _paired(n=3)
    r = verdict_seed_bootstrap(res, threshold=0.5, n_boot=200)
    each = [verdict_agreement(np.array([p["gt_final_coverage_per_seed"] for p in x["policies"]]) >= 0.5,
                              np.array([p["wm_final_coverage_per_seed"] for p in x["policies"]]) >= 0.5)["kappa"]
            for x in res]
    assert r["point"]["kappa"] == pytest.approx(np.mean(each))
    lo, hi = r["ci"]["kappa"]
    assert lo <= r["point"]["kappa"] <= hi and r["threshold"] == 0.5


def test_verdict_bootstrap_uses_the_task_threshold_and_checks_pairing():
    from modo_sim.bench.seeds import verdict_seed_bootstrap

    assert verdict_seed_bootstrap(_paired(), n_boot=20)["threshold"] == 0.95
    with pytest.raises(ValueError, match="split"):
        verdict_seed_bootstrap(_paired({"split": "dev"}), n_boot=10)
