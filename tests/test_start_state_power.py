# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Start-state subsampling power analysis (issue #124)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import start_state_power as ssp  # noqa: E402


def _synthetic(noise, n=60, p=6, seed=200000):
    rng = np.random.default_rng(seed)
    means = np.linspace(0.2, 0.8, p)[:, None]
    G = np.clip(means + rng.normal(0, noise, (p, n)), 0, 1)
    W = np.clip(G + rng.normal(0, noise / 2, (p, n)), 0, 1)
    return G, W


def test_well_separated_policies_need_few_start_states():
    G, W = _synthetic(0.01)
    r = ssp.power(G, W, ks=[5, 10, 60], draws=200, seed=1)
    assert r["by_k"][0]["spearman"]["width"] < 0.05
    assert r["smallest_k_spearman_width"] == 5


def test_noisy_policies_need_more_and_width_shrinks_with_k():
    G, W = _synthetic(0.6)
    r = ssp.power(G, W, ks=[5, 20, 40, 60], draws=300, seed=1, width=0.3)
    widths = [b["spearman"]["width"] for b in r["by_k"]]
    assert widths[0] > widths[1] > widths[2] and widths[-1] == 0.0
    assert r["smallest_k_spearman_width"] in (20, 40, 60) and r["smallest_k_spearman_width"] != 5


def test_full_k_equals_the_full_file_and_determinism(tmp_path):
    G, W = _synthetic(0.2)
    r = ssp.power(G, W, draws=50, seed=3)
    assert r["by_k"][-1]["k"] == 60
    assert r["by_k"][-1]["spearman"]["mean"] == r["full"]["spearman"]
    assert ssp.power(G, W, draws=50, seed=3) == r
    rows = [{"policy": str(i), "gt_final_coverage_per_seed": g.tolist(), "wm_final_coverage_per_seed": w.tolist()}
            for i, (g, w) in enumerate(zip(G, W))]
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"summary": {}, "policies": rows}))
    out = tmp_path / "o.json"
    assert ssp.main([str(f), "--ks", "5", "60", "--draws", "20", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert [b["k"] for b in res["by_k"]] == [5, 60] and res["file"] == str(f)
    assert ssp.default_ks(30) == [5, 10, 15, 20, 30]
