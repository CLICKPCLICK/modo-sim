# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""In-domain DINO-WM on Modo data (issue #156): CPU tests with a stand-in encoder, no download."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.external import dinowm_modo as dw  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("dw") / "data"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "3", "--first-seed", "0", "--max-steps", "12", "--workers", "1",
                        "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    return out


@pytest.fixture(scope="module")
def trained(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    path = dw.train(data, out, epochs=3, steps_per_epoch=30, batch=8, dim=64, depth=2, encoder="standin",
                    device="cpu", log=lambda *a: None)
    return path, out


def test_training_learns_and_writes_a_model(trained):
    path, out = trained
    st = torch.load(path, weights_only=True)
    assert st["config"]["encoder"] == "standin" and st["losses"][-1] < st["losses"][0]
    assert (out / "features.pt").exists() and (out / "train_state.pt").exists()


def test_training_resumes(trained, data):
    _, out = trained
    seen = []
    dw.train(data, out, epochs=4, steps_per_epoch=30, batch=8, dim=64, depth=2, encoder="standin", device="cpu",
             log=seen.append)
    assert seen[0] == "resumed at epoch 3" and len(seen) == 2            # only epoch 4 ran
    assert len(torch.load(out / "dinowm_modo.pt", weights_only=True)["losses"]) == 4


def test_adapter_shapes_and_batch_parity(trained, monkeypatch):
    from modo_sim.bench.fidelity import run_benchmark

    path, _ = trained
    backend = dw.DinoWMModoBackend(path, device="cpu", encoder=dw.build_encoder("standin"))
    wm = dw.DinoWMModo(backend)
    frames = np.zeros((3, 128, 128, 3), np.uint8)
    poses = wm.reset(frames, np.zeros((2, 2), np.float32))
    assert poses.shape == (3, 6)
    p = wm.step(np.array([0.5, 0.0], np.float32))
    assert p.shape == (6,) and abs(np.hypot(p[4], p[5]) - 1) < 1e-5

    monkeypatch.setattr(dw, "DinoWMModoBackend", lambda *a, **k: backend)
    monkeypatch.setenv("MODO_DINOWM_CKPT", str(path))
    monkeypatch.chdir(ROOT)
    kw = dict(seeds=2, horizon=8, bootstrap=0)
    single = run_benchmark("benchmarks.external.dinowm_modo:DinoWMModo", batch=False, **kw)
    batched = run_benchmark("benchmarks.external.dinowm_modo:DinoWMModo", batch=True, **kw)
    for a, b in zip(single["policies"], batched["policies"]):
        np.testing.assert_allclose(a["wm_final_coverage_per_seed"], b["wm_final_coverage_per_seed"], atol=1e-6)


def test_missing_checkpoint_message(monkeypatch):
    monkeypatch.delenv("MODO_DINOWM_CKPT", raising=False)
    with pytest.raises(RuntimeError, match="MODO_DINOWM_CKPT"):
        dw.DinoWMModo()


def test_tiny_model_passes_the_api_check(trained, monkeypatch):
    """Acceptance criterion of #156: the adapter passes modo_sim.bench.check with a tiny model."""
    from modo_sim.bench.check import check

    path, _ = trained
    backend = dw.DinoWMModoBackend(path, device="cpu", encoder=dw.build_encoder("standin"))
    monkeypatch.setattr(dw, "DinoWMModoBackend", lambda *a, **k: backend)
    monkeypatch.setenv("MODO_DINOWM_CKPT", str(path))
    monkeypatch.chdir(ROOT)
    rep = check("benchmarks.external.dinowm_modo:DinoWMModo", episodes=2, steps=8)
    assert rep["ok"], rep["errors"]
