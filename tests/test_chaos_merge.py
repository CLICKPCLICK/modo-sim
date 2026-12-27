# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Chaos-map merging and the verdict ceiling (benchmarks/chaos_merge.py, issue #236)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import chaos_merge as cm  # noqa: E402

SETTINGS = {"horizon": 150, "copies": 4, "radius_m": 5e-4, "yaw_deg": 0.1, "env_id": "ModoPushT-v0",
            "planner_scene": "None", "mujoco_version": "4.2.0"}


def _seed(seed, covs):
    succ = [c >= 0.95 for c in covs]
    return {"seed": seed, "coverage": covs, "coverage_spread": max(covs) - min(covs),
            "success_rate": float(np.mean(succ)), "success_flips": bool(0 < sum(succ) < len(succ))}


def _part(path, seeds, policies=("expert_eps0", "dp_a"), **changes):
    rows = []
    for k, name in enumerate(policies):
        per = []
        for s in seeds:
            if s % 2:   # odd start states flip: 3 of 5 copies succeed
                per.append(_seed(s, [0.96, 0.97, 0.5, 0.98, 0.6]))
            else:
                per.append(_seed(s, [0.2 + 0.1 * k] * 5))
        rows.append({"policy": name, "per_seed": per})
    doc = {**SETTINGS, **changes, "seeds": len(seeds), "first_seed": seeds[0], "policies": rows}
    path.write_text(json.dumps(doc))
    return path


def test_ceiling_formula_on_synthetic_data():
    c = cm.verdict_ceiling([0.0, 1.0, 0.0, 1.0])            # nothing flips: a perfect evaluator is possible
    assert c["agreement_ceiling"] == 1.0 and c["kappa_ceiling"] == pytest.approx(1.0) and c["flip_rate"] == 0
    c = cm.verdict_ceiling([0.5, 0.5])                       # pure coins: agreement 0.5, no skill possible
    assert c["agreement_ceiling"] == 0.5 and c["kappa_ceiling"] == pytest.approx(0.0)
    p = np.array([0.0, 1.0, 0.8, 0.3])
    agree = (1 + 1 + 0.8 + 0.7) / 4
    g, w = p.mean(), 0.5                                     # predicts fail, pass, pass, fail
    chance = g * w + (1 - g) * (1 - w)
    c = cm.verdict_ceiling(p)
    assert c["agreement_ceiling"] == pytest.approx(agree)
    assert c["kappa_ceiling"] == pytest.approx((agree - chance) / (1 - chance))
    assert c["flip_rate"] == 0.5
    assert cm.verdict_ceiling([0.0, 0.0])["kappa_ceiling"] is None  # every verdict the same: undefined
    # simulated check: an oracle-like evaluator on sampled verdicts reaches the ceiling on average
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 400)
    sims = []
    for _ in range(200):
        g_v = rng.uniform(size=p.size) < p
        w_v = p > 0.5
        sims.append(np.mean(g_v == w_v))
    assert np.mean(sims) == pytest.approx(cm.verdict_ceiling(p)["agreement_ceiling"], abs=0.005)


def test_merge_two_parts_with_different_start_states(tmp_path):
    a = _part(tmp_path / "a.json", [200000, 200001])
    b = _part(tmp_path / "b.json", [200002, 200003])
    res = cm.merge([a, b])
    assert [r["policy"] for r in res["policies"]] == ["expert_eps0", "dp_a"]
    for r in res["policies"]:
        assert [s["seed"] for s in r["per_seed"]] == [200000, 200001, 200002, 200003]
        assert r["flip_rate"] == 0.5 and r["seeds"] == 4
        assert r["ceiling"]["agreement_ceiling"] == pytest.approx((1 + 0.6 + 1 + 0.6) / 4)
    assert res["track"]["episodes"] == 8 and res["track"]["flip_rate"] == 0.5
    assert len(res["parts"]) == 2 and all(len(p["sha256"]) == 64 for p in res["parts"])
    assert res["horizon"] == 150 and res["copies"] == 4


def test_merge_two_parts_with_different_policies(tmp_path):
    a = _part(tmp_path / "a.json", [200000, 200001], policies=("expert_eps0",))
    b = _part(tmp_path / "b.json", [200000, 200001], policies=("cem_eps0",))
    res = cm.merge([a, b])
    assert [r["policy"] for r in res["policies"]] == ["expert_eps0", "cem_eps0"]


@pytest.mark.parametrize("change", [{"radius_m": 1e-3}, {"copies": 8}, {"horizon": 100}, {"mujoco_version": "3.3.0"},
                                    {"env_id": "ModoPushL-v0"}])
def test_merge_refuses_parts_with_different_settings(tmp_path, change):
    a = _part(tmp_path / "a.json", [200000])
    b = _part(tmp_path / "b.json", [200001], **change)
    with pytest.raises(ValueError, match="different settings"):
        cm.merge([a, b])


def test_merge_refuses_conflicting_episodes_and_cli(tmp_path, capsys):
    a = _part(tmp_path / "a.json", [200000, 200001])
    b = _part(tmp_path / "b.json", [200001])
    d = json.loads(b.read_text())
    d["policies"][0]["per_seed"][0]["coverage"] = [0.1] * 5
    b.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="differs"):
        cm.merge([a, b])
    c = _part(tmp_path / "c.json", [200001])                 # the same episode again, identical: fine
    out = tmp_path / "m.json"
    assert cm.main([str(a), str(c), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["policies"][0]["seeds"] == 2
    assert "kappa ceiling" in capsys.readouterr().out
