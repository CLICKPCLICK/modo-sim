# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""LeWorldModel adapter (benchmarks/external/lewm_modo.py), dry run with a stand-in model (issue #55)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.external import lewm_modo as lm  # noqa: E402
from modo_sim.bench.world_model_api import load_world_model  # noqa: E402

FS = 5


class StandInBackend:
    """Latent = pose; a model step moves the block by the chunk's summed pusher displacement."""

    frameskip, history = FS, 3

    def encode(self, frames):
        assert frames.ndim == 4 and frames.shape[-1] == 3
        return {"pose": np.tile([[0.0, 0.0, 0.1, -0.05, 1.0, 0.0]], (len(frames), 1))}

    def predict(self, st, chunk):
        assert chunk.shape == (FS, 2)
        p = st["pose"].copy()
        p[:, 2:4] += chunk.sum(0) * lm.MODO_ACTION_M * 0.5
        return {"pose": p}

    def readout(self, st):
        return st["pose"]


class StandInLeWM(lm.LeWM):
    name = "lewm stand-in"

    def __init__(self, backend=None):
        super().__init__(backend or StandInBackend())


def _episode(T=23):
    rng = np.random.default_rng(0)
    return {"rgb": rng.integers(0, 255, (T + 1, 16, 16, 3), dtype=np.uint8),
            "state": rng.normal(size=(T + 1, 11)).astype(np.float32),
            "action": rng.uniform(-1, 1, (T, 2)).astype(np.float32)}


def test_training_windows():
    ep = _episode()
    wins = lm.sequences([ep], frameskip=FS, history=3)
    assert wins[0] == (0, 0) and wins[-1] == (0, 23 - 4 * FS) and len(wins) == 23 - 4 * FS + 1
    fr, ac, st = lm.window(ep, 2, FS, 4)
    assert fr.shape == (4, 16, 16, 3) and ac.shape == (4, 2 * FS) and st.shape == (4, 11)
    assert np.array_equal(fr[1], ep["rgb"][2 + FS]) and np.array_equal(ac[1], ep["action"][2 + FS:2 + 2 * FS].reshape(-1))


def test_pose_and_yaw_helpers():
    s = np.arange(11, dtype=np.float32)
    assert lm.pose_of(s).tolist() == [0, 1, 4, 5, 6, 7]
    u = lm.unit_yaw(np.array([[0, 0, 0, 0, 3.0, 4.0], [0, 0, 0, 0, 0.0, 0.0]]))
    assert np.allclose(u[0, 4:], [0.6, 0.8]) and np.allclose(u[1, 4:], [1.0, 0.0])


def test_preprocess_shape_and_normalisation():
    x = lm.preprocess(np.full((2, 3, 128, 128, 3), 255, np.uint8), 56)
    assert tuple(x.shape) == (2, 3, 3, 56, 56)
    assert float(x[0, 0, 0].mean()) == pytest.approx((1 - 0.485) / 0.229, abs=1e-4)


def test_adapter_chunks_actions_by_frameskip():
    wm = StandInLeWM()
    assert wm.reset(np.zeros((1, 128, 128, 3), np.uint8), np.zeros((0, 2), np.float32)).shape == (1, 6)
    for _ in range(FS - 1):
        p = wm.step(np.array([0.5, 0.0]))
        assert np.allclose(p[2:4], [0.1, -0.05])                 # block waits for the model step
    assert p[0] == pytest.approx((FS - 1) * 0.5 * lm.MODO_ACTION_M)
    p = wm.step(np.array([0.5, 0.0]))
    assert p[2] == pytest.approx(0.1 + FS * 0.5 * lm.MODO_ACTION_M * 0.5)


def test_lazy_loading_and_clear_errors(monkeypatch):
    wm = load_world_model("benchmarks.external.lewm_modo:LeWM")
    assert wm.context == 1 and wm._backend is None and not wm.privileged
    monkeypatch.delenv("MODO_LEWM_REPO", raising=False)
    with pytest.raises(RuntimeError, match="MODO_LEWM_REPO"):
        lm.LeWM().backend


def test_batch_and_single_give_the_same_result():
    from modo_sim.bench.fidelity import run_benchmark

    kw = dict(references=True, seeds=3, horizon=12, bootstrap=0)
    a = run_benchmark(f"{__name__}:StandInLeWM", batch=False, **kw)
    b = run_benchmark(f"{__name__}:StandInLeWM", batch=True, **kw)
    for pa, pb in zip(a["policies"], b["policies"]):
        assert pa["wm_final_coverage_per_seed"] == pb["wm_final_coverage_per_seed"], pa["policy"]


@pytest.mark.skipif(not os.environ.get("MODO_LEWM_REPO"), reason="needs a clone of le-wm (MODO_LEWM_REPO)")
def test_tiny_real_training_round_trip(tmp_path):
    pytest.importorskip("transformers")
    from modo_sim.data import collect_episode

    for s in range(2):
        collect_episode(s, policy="random", max_steps=30, out_dir=tmp_path / "d")
    lm.train(os.environ["MODO_LEWM_REPO"], tmp_path / "d", tmp_path / "b.pt", epochs=1, batch=4, readout_epochs=1,
             img_size=56, log=lambda *_: None)
    be = lm.LeWMBackend(os.environ["MODO_LEWM_REPO"], tmp_path / "b.pt")
    wm = lm.LeWM(be)
    poses = wm.reset(np.zeros((1, 128, 128, 3), np.uint8), np.zeros((0, 2), np.float32))
    assert poses.shape == (1, 6) and np.allclose(np.linalg.norm(poses[:, 4:], axis=1), 1, atol=1e-5)
    for _ in range(be.frameskip * 2):
        assert wm.step(np.zeros(2)).shape == (6,)


@pytest.mark.skipif(not os.environ.get("MODO_LEWM_REPO"), reason="needs a clone of le-wm (MODO_LEWM_REPO)")
def test_stopped_and_resumed_training_matches_one_run(tmp_path):
    pytest.importorskip("transformers")
    import torch

    from modo_sim.data import collect_episode

    for s in range(2):
        collect_episode(s, policy="random", max_steps=30, out_dir=tmp_path / "d")
    kw = dict(epochs=2, batch=4, readout_epochs=1, img_size=56, log=lambda *_: None, device="cpu")
    repo = os.environ["MODO_LEWM_REPO"]
    one = lm.train(repo, tmp_path / "d", tmp_path / "one.pt", **kw)
    ck = tmp_path / "ck.pt"
    assert lm.train(repo, tmp_path / "d", tmp_path / "two.pt", ckpt=ck, max_minutes=0, **kw) is None
    assert torch.load(ck, weights_only=False)["epoch"] == 1 and not (tmp_path / "two.pt").exists()
    two = lm.train(repo, tmp_path / "d", tmp_path / "two.pt", ckpt=ck, **kw)
    for k, v in one["model"].items():
        assert torch.equal(v, two["model"][k]), k
    with pytest.raises(ValueError, match="other settings"):
        lm.train(repo, tmp_path / "d", tmp_path / "x.pt", ckpt=ck, **{**kw, "epochs": 3})


def test_rng_state_is_restored_from_any_device():
    # map_location="cuda" loads the saved RNG state onto the GPU; torch.set_rng_state needs a CPU byte tensor
    torch = pytest.importorskip("torch")
    state = torch.get_rng_state()
    moved = state.to(torch.float32)  # stands in for a tensor that is not a CPU uint8 tensor
    torch.set_rng_state(lm._rng_state(moved))
    assert torch.equal(torch.get_rng_state(), state)
