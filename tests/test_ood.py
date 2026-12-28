# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Out-of-distribution policy detector (issue #472)."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from modo_sim.bench import ood

ROOT = Path(__file__).resolve().parents[1]


def test_reference_scale_and_distance():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(3000, 11))
    ref = ood.StateReference(data, k=5)
    same = ref.score(rng.normal(size=(400, 11)), stride=1)
    far = ref.score(rng.normal(size=(400, 11)) + 6.0, stride=1)
    assert 0.8 < same < 1.25                          # new draws from the training distribution: typical
    assert far > 3 * same
    with pytest.raises(ValueError, match="finite"):
        ood.StateReference(np.full((50, 11), np.nan))
    with pytest.raises(ValueError, match="no states"):
        ref.score(np.zeros((0, 11)))


def test_summary_correlations():
    rows = [{"policy": p, "ood_score": s, "gt_final_coverage": 0.5, "wm_final_coverage": 0.5 + g}
            for p, s, g in (("a", 1.0, 0.01), ("b", 2.0, 0.10), ("c", 3.0, 0.30))]
    verd = {"per_policy": {"a": {"agreement": 0.95}, "b": {"agreement": 0.8}, "c": {"agreement": 0.6}}}
    s = ood.ood_summary(rows, verd)
    assert s["spearman_with_abs_gap"] == pytest.approx(1.0) and s["spearman_with_verdict_error"] == pytest.approx(1.0)
    assert s["verdict_error"]["c"] == pytest.approx(0.4)
    assert ood.ood_summary(rows, None)["spearman_with_verdict_error"] is None
    assert ood.ood_summary([{"policy": "a"}], verd) is None


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("ood") / "data"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "3", "--first-seed", "0", "--max-steps", "40", "--workers", "1", "--out", str(d)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    return d


def test_benchmark_scores_every_policy_without_extra_physics(data, monkeypatch):
    from modo_sim.bench import fidelity as fb

    calls = []
    real = fb.cached_ground_truth
    monkeypatch.setattr(fb, "cached_ground_truth", lambda *a, **k: (calls.append(a[2]), real(*a, **k))[1])
    kw = dict(expert_eps=[0.0], references=True, seeds=2, horizon=10, bootstrap=0, verbose=False)
    res = fb.run_benchmark("oracle", ood_data=data, **kw)
    assert len(calls) == 3 * 2                          # one physics episode per policy and start state, as without
    assert all(np.isfinite(r["ood_score"]) and r["ood_score"] > 0 for r in res["policies"])
    assert set(res["summary"]["ood"]["scores"]) == {"expert_eps0", "random", "hold"}
    plain = fb.run_benchmark("oracle", **kw)
    assert "ood" not in plain["summary"] and all("ood_score" not in r for r in plain["policies"])
    assert set(plain["summary"]) == set(res["summary"]) - {"ood"}
    batch = fb.run_benchmark("oracle", ood_data=data, batch=True, **kw)
    assert [r["ood_score"] for r in batch["policies"]] == pytest.approx([r["ood_score"] for r in res["policies"]])


def test_cli_flag_prints_the_scores(data, tmp_path, monkeypatch, capsys):
    from modo_sim import cli
    from modo_sim.bench import fidelity as fb

    canned = fb.run_benchmark("oracle", expert_eps=[0.0, 0.5], seeds=2, horizon=8, bootstrap=0, verbose=False,
                              ood_data=data)
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        out = copy.deepcopy(canned)
        if "ood_data" not in k:
            out["summary"].pop("ood")
        return out

    monkeypatch.setattr(fb, "run_benchmark", fake)
    base = ["--world-model", "oracle", "--track", "quick", "--skip-check"]
    assert cli.main(base + ["--ood-data", str(data), "--out", str(tmp_path / "o.json")]) == 0
    out = capsys.readouterr().out
    assert seen["ood_data"] == data and "Out-of-distribution score" in out and "expert_eps0.5" in out
    assert json.loads((tmp_path / "o.json").read_text())["summary"]["ood"]["scores"]
    seen.clear()
    assert cli.main(base + ["--out", str(tmp_path / "p.json")]) == 0
    assert "ood_data" not in seen and "Out-of-distribution" not in capsys.readouterr().out
