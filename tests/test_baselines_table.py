# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Baselines table: rollout-free signals next to the headline world model (issue #429)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import baselines_table as bt  # noqa: E402

NAMES = ["dp_a", "dp_b", "dp_c", "expert_eps0", "expert_eps0.5", "random", "hold"]
TRUE = np.array([0.6, 0.7, 0.8, 0.95, 0.5, 0.1, 0.05])


def _fidelity(path: Path, wm_noise: float, n: int = 16, physics_seed: int = 0, wm_seed: int = 1) -> None:
    rng, rw = np.random.default_rng(physics_seed), np.random.default_rng(wm_seed)
    rows = []
    for name, t in zip(NAMES, TRUE):
        g = np.clip(t + rng.normal(0, 0.05, n), 0, 1)
        w = np.clip(g + rw.normal(0, wm_noise, n), 0, 1)
        rows.append({"policy": name, "gt_final_coverage": float(g.mean()), "wm_final_coverage": float(w.mean()),
                     "replay_t_err_cm@10/50/100": [float(t), float(2 * t), float(3 * t)],
                     "gt_final_coverage_per_seed": g.tolist(), "wm_final_coverage_per_seed": w.tolist()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"summary": {"env_id": "ModoPushT-v0", "protocol": "1.0", "split": "test",
                                            "first_seed": 900000, "horizon": 150}, "policies": rows}))


def _results(tmp_path: Path, monkeypatch, physics_seeds=(0, 0, 0)) -> Path:
    res = tmp_path / "results"
    heads = [f"t/head_s{i}.json" for i in range(3)]
    for i, (rel, ps) in enumerate(zip(heads, physics_seeds)):
        _fidelity(res / rel, wm_noise=0.02, physics_seed=ps, wm_seed=10 + i)
    fqe = {}
    for gamma in (0.95, 0.98):
        rel = f"t/fqe_{gamma}.json"
        rng = np.random.default_rng(int(gamma * 100))
        pol = [{"policy": n, "physics_final_coverage": float(t),
                "fqe_discounted_coverage": (t * 0.3 + rng.normal(0, 0.05, 3)).tolist()} for n, t in zip(NAMES, TRUE)]
        (res / rel).write_text(json.dumps({"setting": {"seeds": 30, "first_seed": 200000}, "policies": pol}))
        fqe[gamma] = rel
    # action error, lower is better: an exact reverse of the truth ranks perfectly
    (res / "t/action.json").write_text(json.dumps({"held_out_windows": 50,
                                                   "action_error_cm": {n: float(2 - t) for n, t in zip(NAMES, TRUE)}}))
    (res / "t/val.json").write_text(json.dumps({"scores": {"dp_a": {}, "dp_b": {}}}))
    (res / "registry.json").write_text(json.dumps({"files": []}))
    monkeypatch.setattr(bt, "RESULTS", res)
    monkeypatch.setattr(bt, "HEADLINE", heads)
    monkeypatch.setattr(bt, "FQE", fqe)
    monkeypatch.setattr(bt, "ACTION_ERROR", "t/action.json")
    monkeypatch.setattr(bt, "VAL_LOSS", "t/val.json")
    monkeypatch.setattr(bt, "RESAMPLES", 100)
    return res


def _row(res: dict, signal: str) -> dict:
    return next(r for r in res["rows"] if r["signal"] == signal)


def test_rows_signs_and_intervals(tmp_path, monkeypatch):
    _results(tmp_path, monkeypatch)
    res = bt.run()
    assert [r["signal"] for r in res["rows"]][1:] == ["FQE, gamma 0.95", "FQE, gamma 0.98",
                                                     "world-model replay error, 10 steps", "policy action error"]
    assert res["physics"]["core"] == NAMES[:5] and res["physics"]["n_start_states"] == 16
    act = _row(res, "policy action error")
    g = np.array([np.mean(r["gt_final_coverage_per_seed"]) for r in
                  json.loads((bt.RESULTS / bt.HEADLINE[0]).read_text())["policies"]])
    assert np.array_equal(np.argsort(g), np.argsort(TRUE))              # the fixture keeps the true order
    assert act["all"]["point"]["spearman"] == pytest.approx(1.0)        # lower-is-better was negated
    assert act["all"]["point"]["mmrv"] == pytest.approx(0.0)
    assert act["n_replicates"] == 1 and act["higher_is_better"] is False
    for r in res["rows"]:
        for pool in ("all", "core"):
            lo, hi = r[pool]["ci95"]["spearman"]
            assert -1 <= lo <= hi <= 1
            assert r[pool]["n_dropped"]["spearman"] == 0
    assert _row(res, "FQE, gamma 0.95")["n_replicates"] == 3
    replay = _row(res, "world-model replay error, 10 steps")
    # the fixture's error grows with true coverage, so lower-is-better ranks it in exact reverse
    assert replay["n_replicates"] == 3 and replay["all"]["point"]["spearman"] == pytest.approx(-1.0)
    wm = res["rows"][0]
    assert wm["kind"] == "world model" and wm["n_replicates"] == 3
    assert wm["all"]["point"]["spearman"] > 0.8
    assert {m["signal"] for m in res["not_in_table"]} == {"policy validation loss",
                                                         "world-model validation loss on each policy's data"}


def test_a_committed_baseline_scores_file_adds_a_row(tmp_path, monkeypatch):
    res = _results(tmp_path, monkeypatch)
    reps = [{n: float(t + 0.01 * k) for n, t in zip(NAMES, TRUE)} for k in range(2)]
    (res / "t" / "new.json").write_text(json.dumps({"kind": "baseline_scores", "signal": "toy", "description": "d",
                                                    "higher_is_better": True, "replicates": reps}))
    # files under analysis/ are never read as baselines
    (res / "analysis").mkdir()
    (res / "analysis" / "x.json").write_text(json.dumps({"kind": "baseline_scores", "signal": "ignored",
                                                         "higher_is_better": True, "replicates": reps}))
    out = bt.run()
    assert [r["signal"] for r in out["rows"]][-1] == "toy"
    assert "ignored" not in [r["signal"] for r in out["rows"]]
    assert _row(out, "toy")["source"] == "t/new.json" and _row(out, "toy")["n_replicates"] == 2


def test_missing_policy_or_bad_score_is_refused(tmp_path, monkeypatch):
    res = _results(tmp_path, monkeypatch)
    bad = {n: 0.5 for n in NAMES[:-1]}
    (res / "t" / "bad.json").write_text(json.dumps({"kind": "baseline_scores", "signal": "bad",
                                                    "higher_is_better": True, "replicates": [bad]}))
    with pytest.raises(ValueError, match="no score for"):
        bt.run()
    bad["hold"] = float("nan")
    (res / "t" / "bad.json").write_text(json.dumps({"kind": "baseline_scores", "signal": "bad",
                                                    "higher_is_better": True, "replicates": [bad]}))
    with pytest.raises(ValueError, match="non-finite"):
        bt.run()


def test_headline_files_must_share_one_physics_truth(tmp_path, monkeypatch):
    _results(tmp_path, monkeypatch, physics_seeds=(0, 0, 5))
    with pytest.raises(ValueError, match="physics differs"):
        bt.run()


def test_score_row_bootstrap_levels():
    G = np.tile(TRUE[:, None], (1, 10)) + np.linspace(-0.01, 0.01, 10)
    keep = np.ones(len(TRUE), bool)
    exact = bt.score_row(G, [TRUE.copy()], keep, n_boot=50, seed=0)
    assert exact["point"]["spearman"] == pytest.approx(1.0) and exact["ci95"]["spearman"] == [1.0, 1.0]
    flipped = bt.score_row(G, [TRUE.copy(), -TRUE], keep, n_boot=200, seed=0)
    assert flipped["point"]["spearman"] == pytest.approx(0.0)          # mean of +1 and -1
    assert np.isnan(flipped["metric_of_replicate_mean"]["spearman"])   # the mean score is 0 everywhere
    lo, hi = flipped["ci95"]["spearman"]
    assert lo == pytest.approx(-1.0) and hi == pytest.approx(1.0)      # replicate level is resampled


def test_main_writes_and_check_detects_stale(tmp_path, monkeypatch):
    _results(tmp_path, monkeypatch)
    doc = tmp_path / "baselines.md"
    doc.write_text("# B\n\n<!-- baselines-table -->\nSTALE\n<!-- /baselines-table -->\n")
    monkeypatch.setattr(bt, "OUT", tmp_path / "out.json")
    monkeypatch.setattr(bt, "DOC", doc)
    assert bt.main(["--check"]) == 1
    assert bt.main([]) == 0 and bt.main(["--check"]) == 0
    text = doc.read_text()
    assert "STALE" not in text and "| policy action error | no | 1 |" in text and "Not in the table:" in text
    doc.write_text(text.replace("| policy action error |", "| action error |"))
    assert bt.main(["--check"]) == 1
    doc.write_text("# no block\n")
    assert bt.main([]) == 1


def test_stored_analysis_is_reproduced():
    """Point values of every stored row from the committed files (intervals are checked by --check in CI time)."""
    stored = json.loads(bt.OUT.read_text())
    new = bt.run(resamples=0)
    by_signal = {r["signal"]: r for r in new["rows"]}
    assert stored["physics"] == new["physics"] and stored["not_in_table"] == new["not_in_table"]
    for r in stored["rows"]:
        n = by_signal[r["signal"]]
        for pool in ("all", "core"):
            for key in ("point", "metric_of_replicate_mean"):
                for m, v in r[pool][key].items():
                    assert n[pool][key][m] == pytest.approx(v, abs=1e-12), (r["signal"], pool, key, m)


def test_episode_verdicts_for_the_world_model_and_a_per_start_state_file(tmp_path, monkeypatch):
    res = _results(tmp_path, monkeypatch)
    heads = [json.loads((res / rel).read_text()) for rel in bt.HEADLINE]
    G = np.array([r["gt_final_coverage_per_seed"] for r in heads[0]["policies"]])
    # a classifier that knows every physics verdict exactly, as probabilities
    exact = {n: (G[i] >= bt.SUCCESS).astype(float).tolist() for i, n in enumerate(NAMES)}
    doc = {"kind": "baseline_scores", "signal": "oracle classifier", "description": "d", "higher_is_better": True,
           "replicates": [{n: float(np.mean(v)) for n, v in exact.items()}], "per_start_state": exact,
           "pass_threshold": 0.5, "start_states": {"env_id": "ModoPushT-v0", "first_seed": 900000, "n": 16}}
    (res / "t" / "clf.json").write_text(json.dumps(doc))
    out = bt.run()
    wm = _row(out, "world model (headline, large, 20% expert data)")["verdicts"]
    want = []
    for h in heads:
        W = np.array([r["wm_final_coverage_per_seed"] for r in h["policies"]])
        want.append(bt.verdict_agreement((G >= bt.SUCCESS).ravel(), (W >= bt.SUCCESS).ravel())["agreement"])
    assert wm["point"]["agreement"] == pytest.approx(np.mean(want)) and wm["n_episodes"] == G.size
    clf = _row(out, "oracle classifier")["verdicts"]
    assert clf["point"]["agreement"] == 1.0 and clf["point"]["false_pass_rate"] == 0.0
    assert "verdicts" not in _row(out, "FQE, gamma 0.95")      # no episode-level predictions, no verdicts
    text = bt.table(out)
    assert "| oracle classifier | " in text.split("Episode verdicts")[1]


def test_per_start_state_file_for_other_start_states_is_refused(tmp_path, monkeypatch):
    res = _results(tmp_path, monkeypatch)
    pps = {n: [0.5] * 16 for n in NAMES}
    doc = {"kind": "baseline_scores", "signal": "x", "description": "d", "higher_is_better": True,
           "replicates": [{n: 0.5 for n in NAMES}], "per_start_state": pps, "pass_threshold": 0.5,
           "start_states": {"env_id": "ModoPushT-v0", "first_seed": 200000, "n": 16}}
    (res / "t" / "bad.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="physics truth"):
        bt.run()
    doc["start_states"]["first_seed"] = 900000
    doc["per_start_state"]["hold"] = [0.5] * 3
    (res / "t" / "bad.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="one value per start state"):
        bt.run()


def test_kappa_of_a_constant_verdict_is_zero_and_undefined_when_both_are_constant():
    g = np.array([[True, False, True, False]])
    out = bt.score_verdicts(g, [np.zeros_like(g)], n_boot=20, seed=0)
    assert out["point"]["kappa"] == 0.0 and out["point"]["agreement"] == 0.5
    none = np.zeros((1, 4), bool)
    assert bt.score_verdicts(none, [none.copy()], n_boot=5, seed=0)["point"]["kappa"] is None


def test_budget_variants_keep_largest_and_reject_true_duplicates():
    import pytest

    from benchmarks.baselines_table import split_budget_variants

    def b(budget, src):
        return {"signal": "s", "source": src, "budget": budget}

    keep, skipped = split_budget_variants([b(10, "a"), b(100, "b"), b(30, "c")])
    assert [k["source"] for k in keep] == ["b"]
    assert [s["source"] for s in skipped] == ["c", "a"]
    with pytest.raises(ValueError):
        split_budget_variants([b(10, "a"), b(10, "b")])
    with pytest.raises(ValueError):
        split_budget_variants([b(None, "a"), b(10, "b")])
