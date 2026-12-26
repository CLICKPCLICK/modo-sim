# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World Model v0 option: predict velocities together with poses (issue #101)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.neural.world_model import VEL_IDX, ModoWorldModel, WorldModelConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _fake_episodes(root: Path, n: int = 6, T: int = 12) -> None:
    rng = np.random.default_rng(200000)
    for i in range(n):
        p = root / "chunk_000" / f"episode_{i:06d}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        state = np.zeros((T, 11), np.float32)
        state[:, 0] = np.linspace(-0.1, 0.1, T)
        state[:, 2] = 0.5 + 0.1 * rng.normal(size=T)          # pusher vx, the head's target
        state[:, 6] = 1.0
        rgb = rng.integers(0, 255, (T, 64, 64, 3), dtype=np.uint8)
        np.savez(p, rgb=rgb, state=state, action=rng.uniform(-1, 1, (T - 1, 2)).astype(np.float32),
                 coverage=np.zeros(T - 1, np.float32), success=np.asarray(False), seed=np.asarray(i))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vh")
    _fake_episodes(tmp / "data")
    out = tmp / "run"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_world_model.py"), "--data", str(tmp / "data"),
                        "--episodes", "6", "--val-episodes", "2", "--ae-steps", "3", "--dyn-steps", "3", "--batch", "4",
                        "--unroll", "1", "--horizon", "2", "--eval-windows", "2", "--log-every", "1", "--device", "cpu",
                        "--velocity-head", "--out", str(out)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    return out / "wm.pt"


def test_default_model_has_no_head_and_saves_old_style(tmp_path):
    m = ModoWorldModel()
    assert not hasattr(m, "vel_probe")
    m.save(tmp_path / "m.pt")
    ck = torch.load(tmp_path / "m.pt", weights_only=True)
    assert "velocity_head" not in ck["cfg"]                        # older versions can still load it
    assert not ModoWorldModel.load(tmp_path / "m.pt").cfg.velocity_head
    with pytest.raises(ValueError):
        ModoWorldModel(WorldModelConfig(task="pick_place", action_dim=4, velocity_head=True))


def test_short_cpu_training_run_with_the_head(trained):
    m = ModoWorldModel.load(trained)
    assert m.cfg.velocity_head and hasattr(m, "vel_probe")
    z = torch.zeros(2, m.cfg.latent_channels, 8, 8)
    assert m.read_velocity(z).shape == (2, len(VEL_IDX))


def test_adapter_and_evaluator_use_predicted_velocities(trained, monkeypatch):
    from modo_sim.bench import protocol
    from modo_sim.bench.fidelity import run_benchmark
    from modo_sim.bench.world_model_api import ModoWorldModelV0

    wm = ModoWorldModelV0(trained)
    assert wm.predicts_velocity
    frames = np.zeros((wm.context, 128, 128, 3), np.uint8)
    wm.reset(frames, np.zeros((wm.context - 1, 2), np.float32))
    wm.step(np.array([0.5, 0.0], np.float32))
    v = wm.velocity()
    assert v.shape == (5,)
    wm.reset_batch(frames[None].repeat(2, 0), np.zeros((2, wm.context - 1, 2), np.float32))
    wm.step_batch(np.array([[0.5, 0.0], [0.5, 0.0]], np.float32))
    np.testing.assert_allclose(wm.velocity_batch()[0], v, atol=1e-5)

    calls = []
    real = protocol._with_velocity
    monkeypatch.setattr(protocol, "_with_velocity", lambda *a: calls.append(1) or real(*a))
    kw = dict(seeds=1, horizon=8, bootstrap=0, references=True, expert_eps=())
    single = run_benchmark(str(trained), batch=False, **kw)
    n_single = len(calls)
    batched = run_benchmark(str(trained), batch=True, **kw)
    assert n_single > 0 and len(calls) > n_single                 # both paths read the predicted velocities
    for a, b in zip(single["policies"], batched["policies"]):     # batch and non-batch agree
        np.testing.assert_allclose(a["wm_final_coverage_per_seed"], b["wm_final_coverage_per_seed"], atol=1e-6)
