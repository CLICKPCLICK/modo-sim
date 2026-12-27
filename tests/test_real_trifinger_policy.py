# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Released TriFinger push checkpoints as Modo policies (issue #401), without the real checkpoints."""
import hashlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.real import trifinger_policy as tp  # noqa: E402

HAS_TORCHSCRIPT = all(hasattr(torch.jit, f) for f in ("script", "save", "load"))


class _Tiny(torch.nn.Module):
    """97 -> 9, the push checkpoints' input and output; scaled so some torques exceed the robot's limit."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.lin = torch.nn.Linear(97, 9)
        with torch.no_grad():
            self.lin.weight.copy_(torch.randn(9, 97, generator=g))
            self.lin.bias.zero_()

    def forward(self, x):
        return self.lin(x)


def _write(path, seed=0):
    """A checkpoint file. With TorchScript available it is a real TorchScript file; otherwise a state dict that
    the tests read back with a stand-in loader."""
    m = _Tiny(seed)
    if HAS_TORCHSCRIPT:
        torch.jit.save(torch.jit.script(m), str(path))
    else:
        torch.save(m.state_dict(), path)
    return m


def _loader(path):
    if HAS_TORCHSCRIPT:
        return tp.load_torchscript(path)
    m = _Tiny()
    m.load_state_dict(torch.load(path, weights_only=True))
    return m


@pytest.mark.parametrize("name,step", [("push_policy_120000.pt", 120000), ("model-ep0450.pth", 450),
                                       ("push.pt", None), ("ckpt_3_step_2000.pt", 2000)])
def test_training_step_from_file_name(name, step):
    assert tp.training_step(name) == step


def test_policy_maps_97_to_9_and_clips(tmp_path):
    path = tmp_path / "push_5000.pt"
    m = _write(path)
    pol = tp.TriFingerTorchPolicy(path, loader=_loader)
    assert pol.step == 5000 and pol.name == "push_5000"
    assert pol.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    pol.reset(0)
    obs = np.random.default_rng(1).normal(size=97).astype(np.float32)
    a = pol(obs)
    assert a.shape == (9,) and a.dtype == np.float32
    raw = m(torch.from_numpy(obs[None])).detach().numpy()[0]
    np.testing.assert_allclose(a, np.clip(raw, -0.397, 0.397), rtol=1e-5, atol=1e-6)
    assert np.abs(raw).max() > 0.397 and np.abs(a).max() <= 0.397
    batch = np.random.default_rng(2).normal(size=(4, 97)).astype(np.float32)
    np.testing.assert_allclose(pol(batch)[2], pol(batch[2]), rtol=1e-5, atol=1e-6)
    unclipped = tp.TriFingerTorchPolicy(path, clip=False, loader=_loader)
    np.testing.assert_allclose(unclipped(obs), raw, rtol=1e-5, atol=1e-6)


def test_policy_checks_shapes(tmp_path):
    path = tmp_path / "push_1.pt"
    _write(path)
    pol = tp.TriFingerTorchPolicy(path, loader=_loader)
    with pytest.raises(ValueError, match="97"):
        pol(np.zeros(96, np.float32))
    bad = tp.TriFingerTorchPolicy(path, loader=lambda p: (lambda x: x[:, :8]))
    with pytest.raises(ValueError, match="shape"):
        bad(np.zeros(97, np.float32))


def test_pool_sorted_by_step_with_hashes(tmp_path):
    for i, name in enumerate(["push_30000.pt", "push_1000.pt", "sub/push_200000.pt", "push.pt", "notes.txt"]):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        if p.suffix == ".pt":
            _write(p, seed=i)
        else:
            p.write_text("not a checkpoint")
    pool = tp.build_pool(tmp_path)
    assert [c.step for c in pool] == [1000, 30000, 200000, None]
    assert [c.name for c in pool] == ["push_1000", "push_30000", "push_200000", "push"]
    assert all(c.sha256 == hashlib.sha256(c.path.read_bytes()).hexdigest() for c in pool)
    assert len({c.sha256 for c in pool}) == 4
    rows = tp.pool_manifest(pool, root=tmp_path)
    assert rows[2]["file"] == "sub/push_200000.pt" and rows[0]["step"] == 1000
    pol = pool[0].load(loader=_loader)
    assert pol(np.zeros(97, np.float32)).shape == (9,)
    pool[0].path.write_bytes(pool[1].path.read_bytes())
    with pytest.raises(ValueError, match="changed"):
        pool[0].load(loader=_loader)


def test_pool_refuses_repeated_steps(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _write(tmp_path / "a" / "push_100.pt")
    _write(tmp_path / "b" / "lift_100.pt")
    with pytest.raises(ValueError, match="share"):
        tp.build_pool(tmp_path)
    assert [c.step for c in tp.build_pool(tmp_path, pattern="push_*")] == [100]


@pytest.mark.skipif(not HAS_TORCHSCRIPT, reason="this PyTorch has no TorchScript")
def test_torchscript_round_trip_without_a_loader(tmp_path):
    path = tmp_path / "push_7.pt"
    _write(path)
    assert tp.TriFingerTorchPolicy(path)(np.zeros(97, np.float32)).shape == (9,)


@pytest.mark.skipif(hasattr(torch.jit, "load"), reason="this PyTorch still has torch.jit.load")
def test_clear_error_without_torchscript(tmp_path):
    path = tmp_path / "push_7.pt"
    _write(path)
    with pytest.raises(RuntimeError, match="torch<2.16"):
        tp.TriFingerTorchPolicy(path)
