# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Smoke test for scripts/render_episode.py (issue #263): a few frames, deterministic for the oracle, CPU only."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("render_episode", ROOT / "scripts" / "render_episode.py")
re_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(re_mod)


def test_oracle_frames_are_deterministic(tmp_path):
    a = re_mod.main(["--world-model", "oracle", "--policy", "expert_eps0", "--start-state", "200000",
                     "--horizon", "8", "--out", str(tmp_path / "a")])
    b = re_mod.main(["--world-model", "oracle", "--policy", "expert_eps0", "--start-state", "200000",
                     "--horizon", "8", "--out", str(tmp_path / "b")])
    assert a == b == 0
    fa, fb = sorted((tmp_path / "a").glob("*.png")), sorted((tmp_path / "b").glob("*.png"))
    assert len(fa) == len(fb) == 9
    assert all(x.read_bytes() == y.read_bytes() for x, y in zip(fa, fb))


def test_episode_matches_the_benchmark_score():
    from modo_sim.bench.fidelity import run_benchmark

    ep = re_mod.rollout("frozen", ("expert", 0.0), 200000, horizon=10)
    res = run_benchmark("frozen", expert_eps=(0.0,), references=False, seeds=1, horizon=10, bootstrap=0)
    row = res["policies"][0]
    assert ep["gt_cov"][-1] == pytest.approx(row["gt_final_coverage"])
    assert ep["wm_cov"][-1] == pytest.approx(row["wm_final_coverage"])
    frames = re_mod.frames(ep)
    assert len(frames) == 11 and frames[0].dtype == np.uint8 and frames[0].shape[2] == 3


def test_gif_and_result_settings(tmp_path):
    res = tmp_path / "r.json"
    res.write_text(json.dumps({"summary": {"env_id": "ModoPushT-v0", "protocol": "1.0", "horizon": 6,
                                           "command": "fidelity.py --world-model frozen --velocity diff"}}))
    assert re_mod.settings_from_result(res) == {"env_id": "ModoPushT-v0", "protocol": "1.0", "horizon": 6,
                                                "world_model": "frozen", "velocity": "diff"}
    out = tmp_path / "ep.gif"
    assert re_mod.main(["--result", str(res), "--policy", "hold", "--out", str(out)]) == 0
    from PIL import Image

    assert Image.open(out).n_frames == 7


def test_policy_names():
    assert re_mod.policy_spec("expert_eps0.25") == ("expert", 0.25)
    assert re_mod.policy_spec("cem_eps0") == ("cem", 0.0)
    assert re_mod.policy_spec("mpc_64_16") == ("mpc", 64, 16)
    assert re_mod.policy_spec("sched_ramp_1.0") == ("sched", "ramp", 1.0)
    assert re_mod.policy_spec("random") == ("random",)
    assert re_mod.policy_spec("bc_epochs5", "x.pt") == ("bc", "x.pt")
    with pytest.raises(ValueError):
        re_mod.policy_spec("bc_epochs5")
