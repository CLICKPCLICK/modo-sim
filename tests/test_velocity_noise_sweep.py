# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Velocity-noise sweep analysis (issue #347), on small synthetic result files."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import velocity_noise_sweep as vns  # noqa: E402

NAMES = ["dp_a", "dp_b", "dp_c", "expert_eps0", "expert_eps0.5", "random", "hold"]
MEANS = np.array([0.55, 0.75, 0.9, 0.97, 0.85, 0.1, 0.05])


def _physics(n=30):
    rng = np.random.default_rng(200000)
    return np.clip(MEANS[:, None] + rng.normal(0, 0.06, (len(NAMES), n)), 0, 1)


def _write(tmp_path, name, world_model, g, flip=0.0, seed=1):
    """Result file whose imagined coverage equals physics, with a fraction ``flip`` of episodes pushed across 0.95."""
    rng = np.random.default_rng(seed)
    w = g.copy()
    mask = rng.random(g.shape) < flip
    w[mask] = np.where(g[mask] >= 0.95, 0.80, 0.99)
    rows = [{"policy": nm, "gt_final_coverage": float(gr.mean()), "wm_final_coverage": float(wr.mean()),
             "gt_final_coverage_per_seed": gr.tolist(), "wm_final_coverage_per_seed": wr.tolist()}
            for nm, gr, wr in zip(NAMES, g, w)]
    p = tmp_path / name
    p.write_text(json.dumps({"summary": {"world_model": world_model}, "policies": rows}))
    return p


def test_scale_from_world_model_name():
    assert vns.scale_of("oracle_physics_true_velocity") == 0.0
    assert vns.scale_of("oracle_physics_noisy_velocity") == 1.0
    assert vns.scale_of("oracle_physics_noisy_velocity_x0.5") == 0.5
    assert vns.scale_of("oracle_physics_noisy_velocity_x2") == 2.0
    assert vns.scale_of("oracle_physics") is None
    with pytest.raises(ValueError):
        vns.scale_of("wm_big_mix20_s0")


def test_sweep_orders_points_and_tracks_noise(tmp_path):
    g = _physics()
    true = _write(tmp_path, "true.json", "oracle_physics_true_velocity", g)
    n05 = _write(tmp_path, "n05.json", "oracle_physics_noisy_velocity_x0.5", g, flip=0.05)
    n2 = _write(tmp_path, "n2.json", "oracle_physics_noisy_velocity_x2", g, flip=0.3)
    n1 = _write(tmp_path, "n1.json", "oracle_physics_noisy_velocity", g, flip=0.15)
    fd = _write(tmp_path, "fd.json", "oracle_physics", g, flip=0.2)
    out = vns.sweep([(0.0, true), (2.0, n2), (0.5, n05), (1.0, n1), (None, fd)], resamples=200)
    assert [e["scale"] for e in out["points"]] == [0.0, 0.5, 1.0, 2.0]
    assert out["finite_difference"]["file"] == "fd.json"
    assert out["n_policies"] == len(NAMES) and out["n_start_states"] == 30
    k = [e["kappa"] for e in out["points"]]
    assert k[0] == pytest.approx(1.0) and k == sorted(k, reverse=True)
    assert out["points"][0]["false_fail_rate"] == 0.0
    for e in out["points"][1:] + [out["finite_difference"]]:
        lo, hi = e["kappa_ci95"]
        assert lo <= e["kappa"] <= hi
        lo, hi = e["core_spearman_ci95"]
        assert -1 <= lo <= hi <= 1
        assert e["physics_episodes_differing"] == 0


def test_intervals_are_reproducible(tmp_path):
    g = _physics()
    files = [(0.0, _write(tmp_path, "t.json", "oracle_physics_true_velocity", g)),
             (1.0, _write(tmp_path, "n.json", "oracle_physics_noisy_velocity", g, flip=0.2))]
    a, b = vns.sweep(files, resamples=100, seed=3), vns.sweep(files, resamples=100, seed=3)
    assert a["points"] == b["points"]


def test_mismatched_files_are_refused(tmp_path):
    g = _physics()
    true = _write(tmp_path, "t.json", "oracle_physics_true_velocity", g)
    short = _write(tmp_path, "s.json", "oracle_physics_noisy_velocity", g[:, :20])
    with pytest.raises(ValueError, match="start states"):
        vns.sweep([(0.0, true), (1.0, short)], resamples=10)
    other = json.loads(true.read_text())
    other["policies"][0]["policy"] = "dp_z"
    (tmp_path / "o.json").write_text(json.dumps(other))
    with pytest.raises(ValueError, match="policy pool"):
        vns.sweep([(0.0, true), (1.0, tmp_path / "o.json")], resamples=10)
    with pytest.raises(ValueError, match="repeated"):
        vns.sweep([(0.0, true), (0.0, true)], resamples=10)


def test_cli_writes_json(tmp_path, capsys):
    g = _physics()
    true = _write(tmp_path, "t.json", "oracle_physics_true_velocity", g)
    fd = _write(tmp_path, "fd.json", "oracle_physics", g, flip=0.2)
    n1 = _write(tmp_path, "n1.json", "oracle_physics_noisy_velocity", g, flip=0.1)
    n2 = _write(tmp_path, "n2.json", "oracle_physics_noisy_velocity_x2", g, flip=0.2)
    out = tmp_path / "sweep.json"
    assert vns.main(["--noisy", str(n1), f"2={n2}", "--true", str(true), "--fd", str(fd), "--resamples", "50",
                     "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert [e["scale"] for e in d["points"]] == [0.0, 1.0, 2.0] and d["finite_difference"] is not None
    assert "finite diff." in capsys.readouterr().out
    with pytest.raises(ValueError, match="--fd"):
        vns.main(["--noisy", str(fd), "--true", str(true), "--no-fd", "--resamples", "10"])


def test_committed_oracle_files_read():
    """Runs 79a and 79b load and share pool and start states (true velocity standing in for a noisy run)."""
    out = vns.sweep([(0.0, vns.TRUE_FILE), (None, vns.FD_FILE)], resamples=20)
    assert out["n_start_states"] == 80 and len(out["points"]) == 1 and out["finite_difference"] is not None
