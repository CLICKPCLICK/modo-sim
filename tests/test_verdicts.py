import numpy as np
import pytest

from modo_sim.bench.verdicts import verdict_agreement, verdicts_from_rows


def test_hand_made_example():
    gt = [1, 1, 1, 0, 0, 0, 0, 0]
    wm = [1, 1, 0, 1, 1, 0, 0, 0]
    v = verdict_agreement(gt, wm)
    assert (v["both_pass"], v["false_fail"], v["false_pass"], v["both_fail"]) == (2, 1, 2, 3)
    assert v["agreement"] == pytest.approx(5 / 8)
    pg, pw = 3 / 8, 4 / 8
    pe = pg * pw + (1 - pg) * (1 - pw)
    assert v["chance_agreement"] == pytest.approx(pe)
    assert v["kappa"] == pytest.approx((5 / 8 - pe) / (1 - pe))
    assert v["false_pass_rate"] == pytest.approx(2 / 5)
    assert v["false_fail_rate"] == pytest.approx(1 / 3)
    assert v["pass_rate_bias"] == pytest.approx(1 / 8)


def test_perfect_agreement_gives_kappa_one():
    v = verdict_agreement([1, 0, 1, 0], [1, 0, 1, 0])
    assert v["agreement"] == 1.0 and v["kappa"] == pytest.approx(1.0)
    assert v["false_pass_rate"] == 0.0 and v["false_fail_rate"] == 0.0


def test_undefined_cases_are_none_not_zero():
    v = verdict_agreement([1, 1, 1], [1, 1, 1])  # physics never fails, both always pass
    assert v["false_pass_rate"] is None
    assert v["kappa"] is None
    assert v["false_fail_rate"] == 0.0
    empty = verdict_agreement([], [])
    assert empty["n_episodes"] == 0 and empty["agreement"] is None


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        verdict_agreement([1, 0], [1])


def test_rows_with_threshold_and_high_rank_but_wrong_verdicts():
    # Two policies ranked correctly by mean, yet every episode verdict is wrong.
    rows = [
        {"policy": "a", "gt_per_seed": [0.96, 0.90], "wm_per_seed": [0.90, 0.97]},
        {"policy": "b", "gt_per_seed": [0.10, 0.20], "wm_per_seed": [0.20, 0.10]},
    ]
    v = verdicts_from_rows(rows, "gt_per_seed", "wm_per_seed", threshold=0.95)
    assert v["n_episodes"] == 4 and v["threshold"] == 0.95
    assert v["per_policy"]["a"]["agreement"] == 0.0
    assert v["per_policy"]["b"]["agreement"] == 1.0
    assert v["false_pass"] == 1 and v["false_fail"] == 1


def test_rows_without_per_seed_values():
    assert verdicts_from_rows([{"policy": "a"}], "gt_per_seed", "wm_per_seed") is None


def test_binary_rows():
    rows = [{"policy": "p", "g": [1.0, 0.0, 1.0], "w": [1.0, 1.0, 0.0]}]
    v = verdicts_from_rows(rows, "g", "w")
    assert v["false_pass"] == 1 and v["false_fail"] == 1 and "threshold" not in v
    assert np.isclose(v["agreement"], 1 / 3)


def test_auroc_and_extra_metrics():
    from modo_sim.bench.verdicts import _auroc, extra_verdict_metrics, verdict_agreement
    assert _auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert _auroc([0.5, 0.5], [1, 0]) == 0.5
    assert _auroc([0.3], [1]) is None
    v = verdict_agreement([1, 1, 0, 0], [1, 0, 0, 0])
    e = extra_verdict_metrics(v)
    assert abs(e["balanced_accuracy"] - 0.75) < 1e-12
    assert abs(e["mcc"] - (1 / 3) ** 0.5) < 1e-9


def test_deployment_regret_ties_against_model():
    from modo_sim.bench.verdicts import deployment_regret
    r = deployment_regret([0.9, 0.5, 0.7], [0.6, 0.6, 0.1])
    assert r["picked"] == 1 and abs(r["regret"] - 0.4) < 1e-12
    assert deployment_regret([0.9, 0.5], [0.8, 0.2])["regret"] == 0.0


def test_diagnose_shapes_and_bound():
    import importlib.util

    import pytest

    pytest.importorskip("torch")  # the script imports the benchmark, which needs the [train] extra
    import pathlib

    spec = importlib.util.spec_from_file_location("vd", pathlib.Path(__file__).parents[1] / "benchmarks" / "verdict_diagnostics.py")
    vd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vd)
    rows = [{"policy": "a", "gt_final_coverage_per_seed": [1.0, 0.96, 0.2, 0.97], "wm_final_coverage_per_seed": [0.92, 0.97, 0.1, 0.5]},
            {"policy": "b", "gt_final_coverage_per_seed": [0.1, 0.2, 0.3, 0.96], "wm_final_coverage_per_seed": [0.2, 0.1, 0.3, 0.96]}]
    r = vd.diagnose(rows, n_boot=50)
    assert r["n_false_fail"] == 2
    assert r["false_fail_clean_share_wm_below_0.8"] == 0.5 and r["false_fail_near_miss_share_wm_0.9_plus"] == 0.5
    assert r["deployment_regret"] <= r["mmrv_regret_bound"] + 1e-12
