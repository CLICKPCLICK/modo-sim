# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Start-state power analysis (issue #367)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import power_analysis as pa  # noqa: E402

from modo_sim.bench.fidelity import bootstrap_ci  # noqa: E402
from modo_sim.bench.metrics import TRIVIAL_POLICIES  # noqa: E402


def _rows(n=60, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    means = [0.98, 0.85, 0.7, 0.55, 0.4, 0.2, 0.1, 0.05]
    names = [f"p{i}" for i in range(6)] + ["random", "hold"]
    rows = []
    for name, m in zip(names, means):
        g = np.clip(m + rng.normal(0, 0.15, n), 0, 1)
        w = np.clip(g + rng.normal(0, noise, n), 0, 1)
        rows.append({"policy": name, "gt_final_coverage_per_seed": list(g), "wm_final_coverage_per_seed": list(w)})
    return rows


def test_needed_takes_the_point_from_which_the_width_stays_below_target():
    assert pa.needed([5, 10, 20, 40], [0.3, 0.05, 0.2, 0.08]) == {"n": 40, "censored": False}
    assert pa.needed([5, 10, 20], [0.3, 0.09, 0.05]) == {"n": 10, "censored": False}
    assert pa.needed([5, 10, 20], [0.3, None, 0.2]) == {"n": 20, "censored": True}


def test_widths_shrink_with_more_start_states_and_match_the_benchmark_at_full_n():
    rows = _rows()
    c = pa.curve(rows, grid=(10, 30), subsamples=5, n_boot=200)
    assert c["n"] == [10, 30, 60]
    assert c["core_spearman"][0] > c["core_spearman"][-1]
    full = bootstrap_ci(rows, 200, seed=0, exclude=TRIVIAL_POLICIES)["spearman"]   # summary.core.ci95's function
    assert c["core_spearman"][-1] == pytest.approx(full[1] - full[0])


def test_kappa_width_uses_the_benchmark_threshold_and_cluster_bootstrap():
    rows = _rows()
    w = pa.widths(rows, n_boot=100)
    assert w["kappa"] is not None and 0 <= w["kappa"] <= 2
    never = [{**r, "wm_final_coverage_per_seed": [0.0] * 60} for r in rows]       # the model never passes
    k = pa.widths(never, n_boot=50)["kappa"]
    assert k is None or k == pytest.approx(0.0, abs=1e-9)


def test_cli_on_a_stored_file(tmp_path, capsys):
    f = "push_t/fidelity_wm_kit_mixed_80seeds_p10_kaggle_run89d.json"
    out = tmp_path / "p.json"
    assert pa.main([f, "--subsamples", "2", "--n-boot", "30", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    e = res["files"][f]
    assert e["n_start_states"] == 80 and e["curve"]["n"][-1] == 80
    assert set(e["needed"]) == {"core_spearman", "kappa"}
    assert f in capsys.readouterr().out
    assert all(pa._has_seeds(x) for x in pa.leaderboard_files())


def test_projection_follows_one_over_root_n_and_flags_constant_metrics():
    ns = [10, 20, 40, 80]
    w = [0.8 / np.sqrt(n) for n in ns]                     # a = 0.8 -> 64 start states for width 0.1
    q = pa.projected(ns, w)
    assert q["a"] == pytest.approx(0.8) and q["n"] == 64 and not q["constant"]
    assert pa.projected(ns, [0.0] * 4) == {"constant": True}
    assert pa.projected([5, 80], [0.3, None]) is None


def test_a_projection_below_a_censored_measurement_is_flagged():
    q = pa._checked({"constant": False, "a": 0.5, "n": 25}, {"n": 80, "censored": True})
    assert q["fit_disagrees"] and q["n"] is None
    assert pa._checked({"constant": False, "a": 2.0, "n": 400}, {"n": 80, "censored": True})["n"] == 400
