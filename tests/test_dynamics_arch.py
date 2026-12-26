# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World Model v0 dynamics options: depth, the transformer dynamics, and resuming the dynamics stage."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.neural.world_model import DynamicsTransformer, ModoWorldModel, WorldModelConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "training" / "train_world_model.py"


def _fake_episodes(root: Path, n: int = 6, T: int = 12) -> None:
    rng = np.random.default_rng(200000)
    for i in range(n):
        p = root / "chunk_000" / f"episode_{i:06d}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        state = np.zeros((T, 11), np.float32)
        state[:, 0] = np.linspace(-0.1, 0.1, T)
        state[:, 6] = 1.0
        rgb = rng.integers(0, 255, (T, 64, 64, 3), dtype=np.uint8)
        np.savez(p, rgb=rgb, state=state, action=rng.uniform(-1, 1, (T - 1, 2)).astype(np.float32),
                 coverage=np.zeros(T - 1, np.float32), success=np.asarray(False), seed=np.asarray(i))


def _train(data: Path, out: Path, *extra: str, steps: int = 4) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TRAIN), "--data", str(data), "--episodes", "6", "--val-episodes", "2",
                           "--ae-steps", "2", "--dyn-steps", str(steps), "--batch", "4", "--unroll", "1",
                           "--horizon", "2", "--eval-windows", "2", "--log-every", "1", "--device", "cpu",
                           "--out", str(out), *extra], capture_output=True, text=True, timeout=900)


def test_transformer_shapes_and_zero_start():
    cfg = WorldModelConfig(dyn_arch="transformer", dyn_width=64, dyn_blocks=2, dyn_heads=4)
    m = ModoWorldModel(cfg)
    assert isinstance(m.dynamics, DynamicsTransformer)
    z = torch.rand(3, cfg.context, cfg.latent_channels, 8, 8) * 2 - 1
    a = torch.rand(3, cfg.context, cfg.action_dim)
    out = m.dynamics(z, a)
    assert out.shape == (3, cfg.latent_channels, 8, 8)
    torch.testing.assert_close(out, z[:, -1])          # zero-initialised read-out: starts from "nothing moves"
    out.sum().backward()
    assert m.dynamics.out.weight.grad is not None


def test_conv_checkpoints_keep_old_keys_and_transformer_round_trips(tmp_path):
    ModoWorldModel().save(tmp_path / "conv.pt")
    ck = torch.load(tmp_path / "conv.pt", weights_only=True)
    assert "dyn_arch" not in ck["cfg"] and "dyn_heads" not in ck["cfg"]
    assert ModoWorldModel.load(tmp_path / "conv.pt").cfg.dyn_arch == "conv"
    m = ModoWorldModel(WorldModelConfig(dyn_arch="transformer", dyn_width=64, dyn_blocks=2, dyn_heads=4))
    m.save(tmp_path / "tf.pt")
    back = ModoWorldModel.load(tmp_path / "tf.pt")
    assert back.cfg.dyn_arch == "transformer" and back.cfg.dyn_blocks == 2
    with pytest.raises(ValueError, match="divisible"):
        ModoWorldModel(WorldModelConfig(dyn_arch="transformer", dyn_width=60, dyn_heads=8))


def test_training_runs_with_depth_and_transformer(tmp_path):
    _fake_episodes(tmp_path / "data")
    r = _train(tmp_path / "data", tmp_path / "deep", "--dyn-width", "32", "--dyn-blocks", "6")
    assert r.returncode == 0, r.stderr[-2000:]
    assert len(ModoWorldModel.load(tmp_path / "deep" / "wm.pt").dynamics.blocks) == 6
    r = _train(tmp_path / "data", tmp_path / "tf", "--dyn-arch", "transformer", "--dyn-width", "32",
               "--dyn-blocks", "2", "--dyn-heads", "4", "--resume-ae", str(tmp_path / "deep" / "wm_ae.pt"))
    assert r.returncode == 0, r.stderr[-2000:]
    assert ModoWorldModel.load(tmp_path / "tf" / "wm.pt").cfg.dyn_arch == "transformer"


def test_interrupted_dynamics_stage_resumes_to_the_same_model(tmp_path):
    import os

    _fake_episodes(tmp_path / "data")
    first = _train(tmp_path / "data", tmp_path / "ae", "--dyn-width", "32", steps=2)
    assert first.returncode == 0, first.stderr[-2000:]
    ae = str(tmp_path / "ae" / "wm_ae.pt")
    args = ("--dyn-width", "32", "--dyn-ckpt-every", "2", "--resume-ae", ae)
    ref = _train(tmp_path / "data", tmp_path / "ref", *args, steps=6)
    assert ref.returncode == 0, ref.stderr[-2000:]
    os.environ["MODO_DYN_STOP_AT"] = "4"
    try:
        stopped = _train(tmp_path / "data", tmp_path / "cut", *args, steps=6)
    finally:
        del os.environ["MODO_DYN_STOP_AT"]
    assert stopped.returncode == 3 and (tmp_path / "cut" / "dyn_state.pt").exists()
    resumed = _train(tmp_path / "data", tmp_path / "cut", *args, steps=6)
    assert resumed.returncode == 0, resumed.stderr[-2000:]
    assert "resumed at step 5" in resumed.stdout
    assert not (tmp_path / "cut" / "dyn_state.pt").exists()
    a = ModoWorldModel.load(tmp_path / "ref" / "wm.pt").dynamics.state_dict()
    b = ModoWorldModel.load(tmp_path / "cut" / "wm.pt").dynamics.state_dict()
    for k in a:
        torch.testing.assert_close(a[k], b[k])
