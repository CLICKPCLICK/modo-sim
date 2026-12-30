# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Recorded rollouts (#435): a fake recording, hash checks, mismatches refused, and an end-to-end replay."""

import json

import numpy as np
import pytest

import modo_sim.bench.fidelity as fid
from modo_sim.bench.recorded import FORMAT, Recorder, RecordedWorldModel, context_key
from modo_sim.bench.world_model_api import WorldModelAPI, load_world_model


class Drift(WorldModelAPI):
    """A fake world model whose pusher moves by the action; enough to make a recording."""

    context = 2
    name = "drift"

    def reset(self, frames, actions, states=None):
        self.p = np.array([0.0, 0.0, 0.1, 0.1, 1.0, 0.0])
        return np.tile(self.p, (2, 1))

    def step(self, action):
        self.p = self.p.copy()
        self.p[:2] += 0.02 * np.asarray(action)
        return self.p.copy()


def _ctx(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (2, 8, 8, 3), dtype=np.uint8), rng.uniform(-1, 1, (1, 2)).astype(np.float32)


def _record(folder, n_steps=3):
    acts = [np.array([0.5, -0.5]), np.array([1.0, 0.0]), np.array([0.0, 1.0])][:n_steps]
    with Recorder(Drift(), folder, protocol="1.0", env_id="ModoPushT-v0", horizon=n_steps) as rec:
        out = []
        for s in (0, 1):
            f, a = _ctx(s)
            rec.reset(f, a)
            out.append([rec.step(x) for x in acts])
    return acts, out


def test_replay_matches_recording(tmp_path):
    acts, out = _record(tmp_path)
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["format"] == FORMAT and len(man["episodes"]) == 2
    rm = load_world_model(f"recorded:{tmp_path}")
    for s in (0, 1):
        f, a = _ctx(s)
        assert rm.reset(f, a).shape == (2, 6)
        for x, want in zip(acts, out[s]):
            assert np.allclose(rm.step(x), want)


def test_refuses_mismatches(tmp_path):
    acts, _ = _record(tmp_path)
    rm = RecordedWorldModel(tmp_path)
    f, a = _ctx(5)
    with pytest.raises(KeyError):           # an unrecorded context
        rm.reset(f, a)
    f, a = _ctx(0)
    rm.reset(f, a)
    with pytest.raises(ValueError, match="differs from the recorded"):
        rm.step(np.array([-1.0, -1.0]))
    rm.reset(f, a)
    for x in acts:
        rm.step(x)
    with pytest.raises(ValueError, match="past the recorded"):
        rm.step(acts[0])
    for k, v in (("protocol", "v0"), ("env_id", "ModoPushL-v0"), ("horizon", 99)):
        with pytest.raises(ValueError, match=k):
            RecordedWorldModel(tmp_path, **{k: v})


def test_refuses_changed_file(tmp_path):
    _record(tmp_path)
    man = json.loads((tmp_path / "manifest.json").read_text())
    p = tmp_path / man["episodes"][0]["file"]
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    d["poses"] = d["poses"] + 1.0
    np.savez(p, **d)
    rm = RecordedWorldModel(tmp_path)
    key = man["episodes"][0]["context_key"]
    f, a = next(_ctx(s) for s in (0, 1) if context_key(*_ctx(s)) == key)
    with pytest.raises(ValueError, match="SHA-256"):
        rm.reset(f, a)


def test_end_to_end_benchmark_replay(tmp_path, monkeypatch):
    rec_dir = tmp_path / "rec"
    kw = dict(references=True, seeds=1, horizon=5, bootstrap=10, verbose=False)
    real_load = fid.load_world_model
    holder = {}

    def recording_load(spec, **k):
        if spec == "frozen":
            holder.setdefault("rec", Recorder(Drift(), rec_dir, protocol="1.0", env_id="ModoPushT-v0",
                                              horizon=5))
            return holder["rec"]
        return real_load(spec, **k)

    monkeypatch.setattr(fid, "load_world_model", recording_load)
    first = fid.run_benchmark("frozen", **kw)
    holder["rec"].close()
    monkeypatch.setattr(fid, "load_world_model", real_load)
    again = fid.run_benchmark(f"recorded:{rec_dir}", **kw)
    a = {r["policy"]: r["wm_final_coverage_per_seed"] for r in first["policies"]}
    b = {r["policy"]: r["wm_final_coverage_per_seed"] for r in again["policies"]}
    assert a == b
    with pytest.raises(ValueError, match="horizon"):
        fid.run_benchmark(f"recorded:{rec_dir}", **{**kw, "horizon": 6})
