# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Offline ranking baselines for the TriFinger checkpoint pool (issue #462), on a fixture pool: no real data."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.real import RealEpisode, write_episodes  # noqa: E402
from modo_sim.real import trifinger as tf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("trifinger_ope_script", ROOT / "benchmarks" / "trifinger_ope.py")
ope = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ope)

SMALL = {"iters": 2, "steps": 10, "batch": 32}
CUBE = tf.PUSH_SLICES["camera_observation/object_position"][0]
HAS_TORCHSCRIPT = all(hasattr(torch.jit, f) for f in ("script", "save", "load"))


class _Linear(torch.nn.Module):
    """Torques from the first 9 observation values: ``skill`` scales the push toward the goal (the origin)."""

    def __init__(self, skill: float) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(97, 9)
        with torch.no_grad():
            self.lin.weight.zero_()
            self.lin.bias.zero_()
            for i in range(3):
                self.lin.weight[3 * i, CUBE.start + i] = -skill

    def forward(self, x):
        return self.lin(x)


def _act(skill):
    m = _Linear(skill)

    def pol(o):
        with torch.no_grad():
            return m(torch.as_tensor(np.asarray(o, np.float32))).numpy()
    return pol


def _episodes(skills=(0.0, 1.0, 2.0, 3.0), per=4, steps=30, seed=0):
    """Episodes logged by policies of different skill: the cube moves with the push, reward is -distance."""
    rng = np.random.default_rng(seed)
    out = []
    for skill in skills:
        pol = _act(skill)
        for k in range(per):
            o = np.zeros((steps, tf.OBS_DIM), np.float32)
            o[0, CUBE] = rng.uniform(-0.1, 0.1, 3)
            a = np.zeros((steps, 9), np.float32)
            for t in range(steps - 1):
                a[t] = pol(o[t:t + 1])[0] + rng.normal(0, 0.005, 9)
                o[t + 1] = o[t]
                o[t + 1, CUBE] += 0.1 * a[t, [0, 3, 6]]
            reward = -np.linalg.norm(o[:, CUBE], axis=1)
            out.append(RealEpisode(f"fx/{skill}/{k}", "fixture", "trifinger-pro (fixture)", "cube-push", "CC BY 4.0",
                                   "fixture", actions=a, observations={"obs": o, "reward": reward},
                                   success=bool(np.linalg.norm(o[-1, CUBE]) < 0.02), rate_hz=50.0))
    return out


POOL = {f"push_{int(1000 * s)}": _act(s) for s in (0.0, 1.0, 2.0, 3.0)}
REFERENCE = {"push_0": 0.0, "push_1000": 0.3, "push_2000": 0.6, "push_3000": 0.9}


def test_fqe_network_takes_any_sizes():
    from benchmarks import fqe_baseline as fb

    q = fb.QNet(np.zeros(97, np.float32), np.ones(97, np.float32), action_dim=9)
    assert q(torch.zeros(4, 97), torch.zeros(4, 9)).shape == (4,)
    assert fb.QNet(np.zeros(11, np.float32), np.ones(11, np.float32)).net[0].in_features == 13   # Push-T unchanged


def test_logged_return_ranks_the_behaviour_policies():
    eps = _episodes()
    scores = {n: ope.matched_return(p, eps, 0.25)["score"] for n, p in POOL.items()}
    r = ope.ranking(scores, REFERENCE)
    assert r["spearman"] == pytest.approx(1.0) and r["mmrv"] == pytest.approx(0.0)
    m = ope.matched_return(POOL["push_3000"], eps, 0.25)
    assert m["episodes"] == 4 and m["mean_action_mse"] < 1e-3
    assert ope.ranking({"push_0": 1.0}, REFERENCE)["spearman"] is None       # fewer than two in common


def test_fqe_scores_are_finite_deterministic_and_bounded():
    data = ope.fqe_data(_episodes(per=2))
    assert data["s"].shape[1] == 97 and data["a"].shape[1] == 9 and float(data["r"].min()) >= 0.0
    a = ope.fqe_score(POOL["push_3000"], data, 0.9, seed=0, **SMALL)
    b = ope.fqe_score(POOL["push_3000"], data, 0.9, seed=0, **SMALL)
    assert a == b and 0.0 <= a <= 1.0


def test_run_resume_world_model_and_table(tmp_path):
    eps = _episodes(per=2)
    partial = tmp_path / "out.json.partial.json"
    res = ope.run(eps, POOL, REFERENCE, world_model={"push_0": 0.1, "push_1000": 0.2, "push_2000": 0.5, "push_3000": 0.4},
                  settings=SMALL, partial=partial)
    assert res["complete"] and set(res["baselines"]) == {"fqe", "logged_return", "world_model"}
    assert all("needs" in b for b in res["baselines"].values())
    assert res["baselines"]["world_model"]["ranking"]["spearman"] == pytest.approx(0.8)
    saved = json.loads(partial.read_text())
    saved["checkpoints"]["push_0"]["fqe"] = -1.0                           # marks the stored work
    partial.write_text(json.dumps(saved))
    again = ope.run(eps, POOL, REFERENCE, settings=SMALL, partial=partial)
    assert again["baselines"]["fqe"]["scores"]["push_0"] == -1.0           # reused, not refitted
    other = ope.run(eps, POOL, REFERENCE, settings={**SMALL, "seed": 1}, partial=partial)
    assert other["baselines"]["fqe"]["scores"]["push_0"] != -1.0           # other settings: done again
    stopped = ope.run(eps, POOL, REFERENCE, settings={**SMALL, "seed": 2}, partial=tmp_path / "p2.json", deadline=0.0)
    assert not stopped["complete"] and stopped["baselines"]["fqe"]["scores"] == {}
    t = ope.table(res)
    assert t.count("\n") == 4 and "| logged_return | 4 |" in t


def test_needs_rewards():
    ep = _episodes(per=1)[0]
    del ep.observations["reward"]
    with pytest.raises(ValueError, match="rewards"):
        ope.fqe_data([ep])


def test_script_on_a_record_set_and_checkpoint_pool(tmp_path, monkeypatch):
    from modo_sim.real import trifinger_policy as tp

    write_episodes(tmp_path / "records", _episodes(per=2))
    (tmp_path / "ckpt").mkdir()
    for s in (0.0, 1.0, 2.0, 3.0):
        path = tmp_path / "ckpt" / f"push_{int(1000 * s)}.pt"
        if HAS_TORCHSCRIPT:
            torch.jit.save(torch.jit.script(_Linear(s)), str(path))
        else:   # a state dict, read back by a stand-in for the TorchScript loader
            torch.save({"skill": s}, path)
    if not HAS_TORCHSCRIPT:
        monkeypatch.setattr(tp, "load_torchscript", lambda p: _Linear(torch.load(p)["skill"]))
    (tmp_path / "ref.json").write_text(json.dumps(REFERENCE))
    out = tmp_path / "ope.json"
    args = ["--records", str(tmp_path / "records"), "--checkpoints", str(tmp_path / "ckpt"),
            "--reference", str(tmp_path / "ref.json"), "--out", str(out), "--iters", "2", "--steps", "10",
            "--match-fraction", "0.25"]
    assert ope.main(args) == 0
    res = json.loads(out.read_text())
    assert res["track"] == "trifinger-offline-ranking" and len(res["pool"]) == 4
    assert res["baselines"]["logged_return"]["ranking"]["spearman"] == pytest.approx(1.0)
    assert ope.main(args) == 0 and json.loads(out.read_text()) == res     # rerun: same file, from the partial work
