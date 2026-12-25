# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The Push-U track: expert demonstrations, deterministic behaviour-cloning pool, and the modo-eval entry."""

import json

import numpy as np
import pytest

from modo_sim import cli
from modo_sim.bench import pushu_pool


def _fake_demos(n=3, steps=40, seed=0):
    rng = np.random.default_rng(seed)
    return [{"seed": i, "states": rng.normal(size=(steps, 11)).astype(np.float32),
             "actions": rng.uniform(-1, 1, (steps, 2)).astype(np.float32)} for i in range(n)]


def test_expert_demonstrations_on_push_u():
    demos = pushu_pool.collect_demos(1, first_seed=0, max_steps=300)
    d = demos[0]
    assert len(d["states"]) == len(d["actions"]) > 0 and d["states"].shape[1] == 11
    assert np.all(np.abs(d["actions"]) <= 1.0)


def test_bc_training_is_deterministic_and_snapshots_each_epoch():
    a = pushu_pool.train_bc(_fake_demos(), (1, 3), seed=0)
    b = pushu_pool.train_bc(_fake_demos(), (1, 3), seed=0)
    c = pushu_pool.train_bc(_fake_demos(), (1, 3), seed=1)
    assert set(a) == {1, 3}
    for k in a[3]:
        assert np.array_equal(a[3][k].numpy(), b[3][k].numpy())
    assert not np.array_equal(a[3]["net.0.weight"].numpy(), a[1]["net.0.weight"].numpy())
    assert not np.array_equal(a[3]["net.0.weight"].numpy(), c[3]["net.0.weight"].numpy())


def test_pool_is_cached_and_loads_as_bc_policies(tmp_path, monkeypatch):
    from modo_sim.bench.fidelity import make_policy

    calls = []
    monkeypatch.setattr(pushu_pool, "collect_demos", lambda *a, **k: calls.append(a) or _fake_demos())
    paths = pushu_pool.build_pool(tmp_path, verbose=False, epochs=(1, 2), episodes=3)
    assert [p.name for p in paths] == ["bc_pushu_ep1.pt", "bc_pushu_ep2.pt"]
    manifest = json.loads((paths[0].parent / "manifest.json").read_text())
    assert manifest["env_id"] == "ModoPushU-v0" and set(manifest["checkpoints"]) == {p.name for p in paths}
    assert pushu_pool.build_pool(tmp_path, verbose=False, epochs=(2, 1), episodes=3) == paths and len(calls) == 1
    other = pushu_pool.build_pool(tmp_path, verbose=False, epochs=(1, 2), episodes=3, seed=1)
    assert other[0].parent != paths[0].parent
    pol = make_policy(("bc", str(paths[1])))
    pol.reset(0)
    a = pol([np.zeros(11, np.float32)])
    assert a.shape == (2,) and np.all(np.abs(a) <= 1.0) and pol.name == "bc_pushu_ep2"


def test_pushu_track_entry():
    t = cli.tracks_for("ModoPushU-v0")
    assert {"quick", "mixed", "pushu"} <= set(t)
    pu = t["pushu"]
    n = len(pu["bc_epochs"]) + len(pu["expert_eps"]) + 2  # + random, hold
    assert 10 <= n <= 12 and pu["seeds"] == 30 and not pu["steps"]
    assert "pushu" not in cli.tracks_for("ModoPushT-v0")


def test_pushu_track_rejects_another_task(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--world-model", "oracle", "--track", "pushu", "--env-id", "ModoPushL-v0"])
    assert "is for ModoPushU-v0" in capsys.readouterr().err


def test_modo_eval_pushu_runs_end_to_end(tmp_path, monkeypatch):
    small = {**cli.PUSHU_TRACKS["pushu"], "bc_epochs": (1, 2), "expert_eps": (0.5,), "horizon": 8,
             "pool": {"episodes": 2}}
    monkeypatch.setitem(cli.PUSHU_TRACKS, "pushu", small)
    monkeypatch.setattr(pushu_pool, "collect_demos", lambda *a, **k: _fake_demos(2))
    out = tmp_path / "r.json"
    code = cli.main(["--world-model", "oracle", "--track", "pushu", "--seeds", "2", "--workers", "1", "--skip-check",
                     "--pool-dir", str(tmp_path / "pool"), "--gt-cache", str(tmp_path / "gt"), "--out", str(out)])
    assert code == 0
    r = json.loads(out.read_text())
    names = [p["policy"] for p in r["policies"]]
    assert names == ["bc_pushu_ep1", "bc_pushu_ep2", "expert_eps0.5", "random", "hold"]
    assert r["summary"]["track"] == "pushu" and r["summary"]["seeds"] == 2
    assert all(0.0 <= p["gt_final_coverage"] <= 1.0 and 0.0 <= p["wm_final_coverage"] <= 1.0 for p in r["policies"])
