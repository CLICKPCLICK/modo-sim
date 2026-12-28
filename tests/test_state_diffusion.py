# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Small state diffusion world model (issue #474): shapes, seeded sampling, resume and the adapters."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from modo_sim.neural import state_diffusion as sdf

ROOT = Path(__file__).resolve().parents[1]
CFG = sdf.DiffusionConfig(hidden=32, layers=2, train_steps=20, sample_steps=3)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("sdiff") / "data"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "3", "--first-seed", "0", "--max-steps", "30", "--workers", "1", "--out", str(d)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    return d


@pytest.fixture(scope="module")
def ckpt(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("sdiff_run")
    sdf.train(data, out, CFG, steps=30, batch=32, save_every=10, log=lambda *_: None)
    return out / "last.pt"


def test_schedule_and_shapes():
    ab = sdf.alpha_bar(20)
    assert ab.shape == (21,) and ab[0] == pytest.approx(1.0) and torch.all(ab[1:] < ab[:-1])
    m = sdf.build(CFG)
    y = m(torch.zeros(4, sdf.N_OUT), torch.zeros(4, sdf.N_IN), torch.tensor([1, 5, 10, 20]))
    assert y.shape == (4, sdf.N_OUT)
    out = sdf.sample(m, torch.zeros(4, sdf.N_IN), CFG, [torch.Generator().manual_seed(0) for _ in range(4)])
    assert out.shape == (4, sdf.N_OUT) and torch.all(torch.isfinite(out))


def test_sampling_is_deterministic_with_a_seed():
    m = sdf.build(CFG)
    x = torch.randn(3, sdf.N_IN)

    def draw(seed):
        return sdf.sample(m, x, CFG, [torch.Generator().manual_seed(seed) for _ in range(3)])

    torch.testing.assert_close(draw(7), draw(7))
    assert not torch.allclose(draw(7), draw(8))
    # one generator per row: a row's sample does not depend on the other rows
    one = sdf.sample(m, x[1:2], CFG, [torch.Generator().manual_seed(7)])
    torch.testing.assert_close(one[0], draw(7)[1])


def test_resume_gives_the_same_model_as_one_run(data, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    sdf.train(data, a, CFG, steps=12, batch=16, save_every=4, log=lambda *_: None)
    sdf.train(data, b, CFG, steps=8, batch=16, save_every=4, log=lambda *_: None)
    msgs = []
    sdf.train(data, b, CFG, steps=12, batch=16, save_every=4, log=msgs.append)
    assert msgs[0] == "resumed at step 8"
    sa = torch.load(a / "last.pt", weights_only=True)["state_dict"]
    sb = torch.load(b / "last.pt", weights_only=True)["state_dict"]
    for k in sa:
        torch.testing.assert_close(sa[k], sb[k])


def test_training_script(data, tmp_path):
    sys.path.insert(0, str(ROOT / "training"))
    import train_state_diffusion as tsd

    assert tsd.main(["--data", str(data), "--out", str(tmp_path / "r"), "--steps", "4", "--batch", "8",
                     "--hidden", "16", "--layers", "1", "--train-steps", "10", "--sample-steps", "2",
                     "--save-every", "2"]) == 0
    model, cfg = sdf.load(tmp_path / "r" / "last.pt")
    assert cfg.hidden == 16 and cfg.sample_steps == 2 and float(model.y_sd.min()) > 0


def test_adapter_passes_check_and_is_deterministic(ckpt, monkeypatch):
    from modo_sim.bench.check import check

    monkeypatch.setenv(sdf.CKPT_ENV, str(ckpt))
    rep = check("modo_sim.neural.state_diffusion:StateDiffusionWM", episodes=2, steps=8)
    assert rep["ok"], rep
    assert not sdf.StateDiffusionWM().privileged


def test_batch_and_single_give_the_same_results(ckpt, monkeypatch):
    from modo_sim.bench.fidelity import run_benchmark

    monkeypatch.setenv(sdf.CKPT_ENV, str(ckpt))
    kw = dict(seeds=2, horizon=8, bootstrap=0)
    spec = "modo_sim.neural.state_diffusion:StateDiffusionWM"
    a, b = run_benchmark(spec, batch=False, **kw), run_benchmark(spec, batch=True, **kw)
    for x, y in zip(a["policies"], b["policies"]):
        np.testing.assert_allclose(x["wm_final_coverage_per_seed"], y["wm_final_coverage_per_seed"], atol=1e-6)


def test_state_adapter(ckpt):
    from modo_sim.bench.world_model_api import POSE_IDX, StateContext

    wm = sdf.StateDiffusionStateWM(ckpt)
    states = np.zeros((2, 11))
    states[:, 6] = 1.0
    states[:, 4:6] = [0.05, -0.02]
    poses = StateContext(wm).reset(np.zeros((2, 128, 128, 3), np.uint8), np.zeros((1, 2)), states)
    np.testing.assert_allclose(poses, states[:, POSE_IDX], atol=1e-6)
    assert wm.step(np.array([0.3, -0.2])).shape == (6,)
    with pytest.raises(ValueError, match="state track"):
        wm.reset(np.zeros((2, 128, 128, 3), np.uint8), np.zeros((1, 2)))


def test_adapter_needs_a_checkpoint(monkeypatch):
    monkeypatch.delenv(sdf.CKPT_ENV, raising=False)
    with pytest.raises(RuntimeError, match=sdf.CKPT_ENV):
        sdf.StateDiffusionWM()
