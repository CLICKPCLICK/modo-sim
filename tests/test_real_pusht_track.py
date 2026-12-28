# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The real Push-T track as a scored benchmark (issue #407): held-out list, window checks, intervals, result layout."""
import json

import numpy as np
import pytest

from modo_sim.real import pusht_track as pt


def test_stored_heldout_list_is_intact_and_follows_the_split_rule():
    d = pt.load_heldout()
    assert d["dataset"] == "lerobot/columbia_cairlab_pusht_real"
    assert len(d["episodes"]) == 40 and d["episodes"] == sorted(set(d["episodes"]))
    assert all(0 <= e < 136 for e in d["episodes"])
    assert d["sha256"] == pt.episodes_sha256(d["episodes"])
    assert d["episodes"] == pt.heldout_rule(d["rule"]["n_episodes"], d["rule"]["seed"], d["rule"]["fraction"])


def test_changed_list_is_refused(tmp_path):
    d = pt.load_heldout()
    p = tmp_path / "h.json"
    p.write_text(json.dumps({**d, "episodes": d["episodes"][:-1] + [135]}))
    with pytest.raises(ValueError, match="SHA-256"):
        pt.load_heldout(p)


def test_sha_ignores_order_only():
    assert pt.episodes_sha256([3, 1, 2]) == pt.episodes_sha256([1, 2, 3]) != pt.episodes_sha256([1, 2, 4])


def test_check_windows():
    ep = np.repeat([0, 1, 2], 20)
    got = pt.check_windows(ep, {10: np.array([2, 41, 45])}, [0, 2])
    assert got[10].tolist() == [0, 2, 2]
    with pytest.raises(ValueError, match="not in the held-out list"):
        pt.check_windows(ep, {10: np.array([25])}, [0, 2])
    with pytest.raises(ValueError, match="past the end"):
        pt.check_windows(ep, {10: np.array([15])}, [0, 1, 2])
    with pytest.raises(ValueError, match="outside the track"):
        pt.check_windows(ep, {10: np.array([55])}, [0, 1, 2])


def _per_horizon(rng, n_eps=6, per=5):
    eps = np.repeat(np.arange(n_eps) * 3, per)
    k = np.arange(len(eps)) * 7 + 1
    wm = np.abs(rng.normal(0.03, 0.01, (len(eps), 2)))
    refs = {"still": wm * 1.5, "default": wm * 0.6, "fitted": wm * 0.3}
    return {"k": k, "episodes": eps, "world_model": wm, **refs}


def test_bootstrap_resamples_episodes():
    rng = np.random.default_rng(0)
    d = _per_horizon(rng)
    ci = pt.episode_bootstrap({k: d[k] for k in ("world_model", "still", "default", "fitted")}, d["episodes"],
                              n_boot=300)
    for name in ("world_model", "still", "default", "fitted"):
        lo, hi = ci[name]["pos_cm_median"]
        assert lo <= hi
    assert "minus_fitted_pos_cm" in ci["world_model"] and "minus_fitted_pos_cm" not in ci["fitted"]
    lo, hi = ci["world_model"]["minus_fitted_pos_cm"]
    assert lo > 0                                  # the fixture's world model is always worse than the fitted physics
    # one episode: every resample is the same, so the interval collapses to the point estimate
    one = pt.episode_bootstrap({"world_model": d["world_model"][:5]}, d["episodes"][:5], n_boot=50)
    lo, hi = one["world_model"]["pos_cm_median"]
    assert lo == hi == round(float(np.median(d["world_model"][:5, 0]) * 100), 2)


def test_result_layout_and_leaderboard():
    rng = np.random.default_rng(1)
    held = {"dataset": "fixture", "episodes": [0, 3, 6, 9, 12, 15], "sha256": pt.episodes_sha256([0, 3, 6, 9, 12, 15])}
    doc = pt.build_result("wm_x", "track.npz", "ab" * 32, held, {10: _per_horizon(rng), 30: _per_horizon(rng, per=3)},
                          n_boot=100)
    assert pt.validate(doc) == []
    s = doc["summary"]
    assert s["kind"] == "real_pusht_track" and s["heldout_episodes"] == 6
    assert s["horizons"]["1s"]["windows"] == 30 and s["horizons"]["3s"]["windows"] == 18
    assert len(doc["windows"]) == 48 and doc["windows"][0]["horizon"] == "1s"
    assert set(doc["1s"]) == {"world_model", "ref_still", "ref_default", "ref_fitted"}       # the older layout
    lb = doc["leaderboard"]
    assert lb["world_model"] == "wm_x"
    for key in ("world_model", "still", "default", "fitted"):
        for lab in ("1s", "3s"):
            assert f"{key}_{lab}_pos_cm" in lb and len(lb[f"{key}_{lab}_pos_cm_ci95"]) == 2
    assert lb["fitted_1s_pos_cm"] < lb["world_model_1s_pos_cm"] < lb["still_1s_pos_cm"]
    json.dumps(doc, allow_nan=False)
    broken = {**doc, "windows": doc["windows"][1:]}
    assert any("window rows" in p for p in pt.validate(broken))
    assert pt.validate({"summary": {}}) == ["summary.kind is not real_pusht_track"]


def test_lengths_must_agree():
    rng = np.random.default_rng(2)
    d = _per_horizon(rng)
    d["still"] = d["still"][:-1]
    with pytest.raises(ValueError, match="differ in length"):
        pt.build_result("w", "t", "0" * 64, {"episodes": [0], "sha256": "x"}, {10: d})
