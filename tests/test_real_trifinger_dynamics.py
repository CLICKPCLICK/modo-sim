# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""TriFinger push state world model (issue #402) on synthetic episodes with the dataset's layout: no real data."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.real import RealEpisode, read_episodes, write_episodes  # noqa: E402
from modo_sim.real import trifinger as tf  # noqa: E402
from modo_sim.real import trifinger_dynamics as td  # noqa: E402

SMALL = td.Config(members=2, hidden=32, blocks=1, steps=40, batch=64, lr=3e-3, val_fraction=0.25, seed=3,
                  save_every=5)
CUBE = tf.PUSH_SLICES["camera_observation/object_position"][0]
JOINT = tf.PUSH_SLICES["robot_observation/position"][0]


def _episodes(n=8, steps=60, seed=0):
    """Joints follow the torques, the cube drifts with the mean torque of the first finger: learnable dynamics."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        o = np.zeros((steps, tf.OBS_DIM), np.float32)
        a = rng.uniform(-0.3, 0.3, (steps, 9)).astype(np.float32)
        o[0] = rng.normal(0, 0.05, tf.OBS_DIM)
        o[0, tf.PUSH_SLICES["camera_observation/object_orientation"][0]] = [0, 0, 0, 1]
        for t in range(steps - 1):
            o[t + 1] = o[t]
            o[t + 1, JOINT] += 0.01 * a[t]
            o[t + 1, CUBE] += 0.002 * np.array([a[t, :3].mean(), a[t, 3:6].mean(), 0.0])
            o[t + 1, tf.PUSH_SLICES["achieved_goal/object_position"][0]] = o[t + 1, CUBE]
            o[t + 1, tf.PUSH_SLICES["action"][0]] = a[t]
        out.append(RealEpisode(f"fx/{k}", "fixture", "trifinger-pro (simulated)", "cube-push", "Apache-2.0", "fixture",
                               actions=a, observations={"obs": o}, rate_hz=50.0))
    return out


def _weights(path):
    from modo_sim.checkpoints import load_checkpoint
    return load_checkpoint(path)["state_dict"]


def test_dynamic_fields_and_shapes():
    assert len(td.DYN_IDX) == 79 and len(set(td.DYN_IDX.tolist())) == 79
    X, Y = td.transitions(_episodes(n=2, steps=10))
    assert X.shape == (18, tf.OBS_DIM + 9) and Y.shape == (18, 79)
    m = td.build_ensemble(3, 16, 2)
    assert m(torch.zeros(3, 5, 106)).shape == (3, 5, 79)


def test_split_is_by_episode_and_seeded():
    eps = _episodes(n=10, steps=3)
    tr, va = td.split_episodes(eps, 0.3, seed=1)
    assert len(va) == 3 and len(tr) == 7
    assert not {e.episode_id for e in tr} & {e.episode_id for e in va}
    assert [e.episode_id for e in td.split_episodes(eps, 0.3, seed=1)[1]] == [e.episode_id for e in va]
    with pytest.raises(ValueError):
        td.split_episodes(eps[:1], 0.3, 0)


def test_training_is_deterministic(tmp_path):
    eps = _episodes()
    td.train(eps, tmp_path / "a", SMALL, log=lambda *_: None)
    td.train(eps, tmp_path / "b", SMALL, log=lambda *_: None)
    wa, wb = _weights(tmp_path / "a" / td.MODEL_FILE), _weights(tmp_path / "b" / td.MODEL_FILE)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_resume_gives_the_uninterrupted_result(tmp_path):
    eps = _episodes()
    td.train(eps, tmp_path / "full", SMALL, log=lambda *_: None)
    first = td.train(eps, tmp_path / "cut", SMALL, stop_after=17, log=lambda *_: None)
    assert first["step"] == 17 and not first["done"]
    assert (tmp_path / "cut" / td.RESUME_FILE).exists() and not (tmp_path / "cut" / td.MODEL_FILE).exists()
    msgs = []
    second = td.train(eps, tmp_path / "cut", SMALL, log=msgs.append)
    assert second["done"] and msgs[0] == "resumed at step 17/40"
    wf, wc = _weights(tmp_path / "full" / td.MODEL_FILE), _weights(tmp_path / "cut" / td.MODEL_FILE)
    assert all(torch.equal(wf[k], wc[k]) for k in wf)
    hist = json.loads((tmp_path / "cut" / td.HISTORY_FILE).read_text())
    assert len(hist["losses"]) == 40 and set(hist["val_episodes"]).isdisjoint(hist["train_episodes"])


def test_resume_refuses_other_settings(tmp_path):
    eps = _episodes()
    td.train(eps, tmp_path, SMALL, stop_after=5, log=lambda *_: None)
    other = td.Config(**{**SMALL.__dict__, "lr": 1e-4})
    with pytest.raises(ValueError, match="another config"):
        td.train(eps, tmp_path, other, log=lambda *_: None)


def test_rollout_keeps_a_full_observation_and_learns(tmp_path):
    eps = _episodes(n=12, steps=80)
    cfg = td.Config(**{**SMALL.__dict__, "steps": 400, "hidden": 64})
    td.train(eps, tmp_path, cfg, log=lambda *_: None)
    model = td.TriFingerDynamics.load(tmp_path / td.MODEL_FILE)
    _, val = td.split_episodes(eps, cfg.val_fraction, cfg.seed)
    o = val[0].observations["obs"]
    roll = model.rollout(o[None, 0], val[0].actions[None, :10])
    assert roll.shape == (1, 10, 97)
    np.testing.assert_allclose(roll[0, -1, tf.PUSH_SLICES["achieved_goal/object_position"][0]], roll[0, -1, CUBE])
    np.testing.assert_allclose(roll[0, -1, tf.PUSH_SLICES["action"][0]], val[0].actions[9])
    np.testing.assert_array_equal(roll[0, -1, tf.PUSH_SLICES["desired_goal/object_position"][0]],
                                  o[0, tf.PUSH_SLICES["desired_goal/object_position"][0]])
    q = roll[0, -1, tf.PUSH_SLICES["camera_observation/object_orientation"][0]]
    assert abs(np.linalg.norm(q) - 1) < 1e-5
    res = td.evaluate(model, val, stride=10)
    for H in (1, 10, 50):
        r = res[f"H{H}"]
        assert r["n"] > 0 and r["cube_cm_median"] >= 0
    # one-step predictions beat a cube that does not move; longer horizons compound errors, which the full run measures
    assert res["H1"]["cube_cm_median"] < res["H1"]["still_cm_median"]
    assert all(np.isfinite(res[f"H{H}"]["cube_cm_mean"]) for H in (1, 10, 50))


def test_script_runs_on_a_record_set(tmp_path):
    import importlib.util
    from pathlib import Path

    write_episodes(tmp_path / "rs", _episodes(n=6, steps=60))
    assert len(read_episodes(tmp_path / "rs")) == 6
    path = Path(__file__).resolve().parents[1] / "training" / "train_trifinger_dynamics.py"
    spec = importlib.util.spec_from_file_location("train_trifinger_dynamics", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = ["--records", str(tmp_path / "rs"), "--out", str(tmp_path / "out"), "--steps", "20", "--members", "2",
            "--hidden", "16", "--blocks", "1", "--stride", "10", "--save-every", "10"]
    assert mod.main(args) == 0
    res = json.loads((tmp_path / "out" / "eval.json").read_text())
    assert {"H1", "H10", "H50"} <= set(res) and res["val_episodes"] >= 1
