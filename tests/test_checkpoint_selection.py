# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint selection (issue #456): three tiny checkpoints, synthetic results, resume of the scoring step."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("checkpoint_selection", ROOT / "benchmarks" / "checkpoint_selection.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

POLICIES = ["a", "b", "c", "d", "e"]


def _result(gt, wm):
    return {"policies": POLICIES, "gt": np.asarray(gt, float), "wm": np.asarray(wm, float), "summary": {}}


def _gt(seed=0, n=12):
    rng = np.random.default_rng(seed)
    base = np.linspace(0.3, 0.99, len(POLICIES))[:, None]
    return np.clip(base + rng.normal(0, 0.03, (len(POLICIES), n)), 0, 1)


def test_identical_checkpoints_give_no_spread():
    gt = _gt()
    out = cs.analyse({k: _result(gt, gt) for k in ("s1", "s2", "s3")}, resamples=100)
    for m in ("spearman", "kappa"):
        assert out["spread"][m]["range"] == 0 and not out["spread"][m]["range_exceeds_ci"]
    assert out["between_checkpoints"]["lowest_ranking_agreement"]["spearman"] == pytest.approx(1.0)
    assert out["per_checkpoint"]["s1"]["spearman"] == pytest.approx(1.0)


def test_a_reversed_checkpoint_is_flagged():
    gt = _gt()
    res = {"s1": _result(gt, gt), "s2": _result(gt, gt + 0.01), "s3": _result(gt, gt[::-1])}
    out = cs.analyse(res, resamples=100)
    assert out["per_checkpoint"]["s3"]["spearman"] == pytest.approx(-1.0)
    assert out["spread"]["spearman"]["range"] == pytest.approx(2.0)
    assert out["spread"]["spearman"]["range_exceeds_ci"]
    low = out["between_checkpoints"]["lowest_ranking_agreement"]
    assert "s3" in (low["a"], low["b"]) and low["spearman"] == pytest.approx(-1.0)
    lo, hi = out["per_checkpoint"]["s1"]["ci95"]["spearman"]
    assert lo <= out["per_checkpoint"]["s1"]["spearman"] <= hi


def test_checkpoints_must_share_physics_and_pool():
    with pytest.raises(ValueError, match="physics differs"):
        cs.analyse({"s1": _result(_gt(0), _gt(0)), "s2": _result(_gt(1), _gt(1))}, resamples=10)
    with pytest.raises(ValueError, match="at least two"):
        cs.analyse({"s1": _result(_gt(), _gt())})


def test_run_skips_scored_checkpoints(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, check, env):
        calls.append(env["MODO_ENSEMBLE_CKPT"])
        Path(cmd[cmd.index("--out") + 1]).write_text("{}")

    monkeypatch.setattr(cs.subprocess, "run", fake_run)
    cks = [str(tmp_path / f"ens_step{i}.pt") for i in (100, 200)]
    (tmp_path / "res").mkdir()
    (tmp_path / "res" / "ens_step100.json").write_text("{}")      # already scored: resumed, not run again
    out = cs.run_checkpoints(cks, "pkg:WM", "quick-state", tmp_path / "res")
    assert calls == [cks[1]] and set(out) == {"ens_step100", "ens_step200"}


def test_cli_on_result_files(tmp_path):
    gt = _gt()
    for lab, wm in (("s1", gt), ("s2", gt[::-1])):
        rows = [{"policy": p, "gt_final_coverage_per_seed": g.tolist(), "wm_final_coverage_per_seed": w.tolist()}
                for p, g, w in zip(POLICIES, gt, wm)]
        (tmp_path / f"{lab}.json").write_text(json.dumps({"summary": {}, "policies": rows}))
    out = tmp_path / "sel.json"
    assert cs.main(["--results", str(tmp_path / "s1.json"), f"two={tmp_path / 's2.json'}", "--resamples", "50",
                    "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["checkpoints"] == ["s1", "two"] and d["spread"]["spearman"]["range_exceeds_ci"]


def test_ensemble_training_keeps_intermediate_checkpoints(tmp_path):
    pytest.importorskip("torch")
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "2", "--first-seed", "0", "--max-steps", "20", "--workers", "1",
                        "--out", str(tmp_path / "data")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_ensemble_dynamics.py"), "--data",
                        str(tmp_path / "data"), "--out", str(tmp_path / "ens.pt"), "--members", "2", "--steps", "30",
                        "--batch", "16", "--save-every", "10"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    assert sorted(p.name for p in tmp_path.glob("ens*.pt")) == ["ens.pt", "ens_step10.pt", "ens_step20.pt"]
