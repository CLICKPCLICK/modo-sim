# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ONNX export of World Model v0 for the browser demo (scripts/export_onnx.py, issue #264)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import export_onnx as ex  # noqa: E402

from modo_sim.neural.world_model import ModoWorldModel, WorldModelConfig  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    wm = ModoWorldModel(WorldModelConfig()).eval()
    torch.nn.init.normal_(wm.dynamics.out[-1].weight, std=0.02)   # the zero-initialised output would hide errors
    out = tmp_path_factory.mktemp("onnx")
    return wm, out, ex.export(wm, out, tol=1e-4, source={"test": True})


def test_outputs_match_pytorch_within_1e4(exported):
    _, out, man = exported
    assert set(man["max_abs_diff_vs_pytorch"]) == {"encoder", "dynamics", "pose", "decoder"}
    assert all(v <= 1e-4 for v in man["max_abs_diff_vs_pytorch"].values()), man["max_abs_diff_vs_pytorch"]
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk["graphs"]["dynamics"]["inputs"] == {"z_ctx": [2, 4, 16, 8, 8], "a_ctx": [2, 4, 2]}
    for g in on_disk["graphs"].values():
        assert (out / g["file"]).stat().st_size == g["bytes"]


def test_onnx_rollout_matches_pytorch_rollout(exported):
    """Feeding the ONNX graphs their own outputs for 30 steps stays within 1e-4 of ModoWorldModel.rollout."""
    wm, out, _ = exported
    S = {k: ort.InferenceSession(str(out / f"{k}.onnx"), providers=["CPUExecutionProvider"])
         for k in ("encoder", "dynamics", "pose")}
    rng = np.random.default_rng(0)
    frames = rng.uniform(-1, 1, (4, 3, 64, 64)).astype(np.float32)
    ctx_a = rng.uniform(-1, 1, (3, 2)).astype(np.float32)
    fut = rng.uniform(-1, 1, (30, 2)).astype(np.float32)
    with torch.no_grad():
        z0 = wm.encoder(torch.from_numpy(frames))[None]
        ref = wm.read_pose(wm.rollout(z0, torch.from_numpy(ctx_a)[None], torch.from_numpy(fut)[None])[0]).numpy()
    z = S["encoder"].run(None, {"frames": frames})[0][None]
    acts, poses = list(ctx_a), []
    for a in fut:
        zn = S["dynamics"].run(None, {"z_ctx": z[:, -4:], "a_ctx": np.stack(acts[-3:] + [a])[None]})[0]
        z = np.concatenate([z, zn[:, None]], 1)[:, -4:]
        acts.append(a)
        poses.append(S["pose"].run(None, {"latents": zn})[0][0])
    assert np.abs(np.array(poses) - ref).max() <= 1e-4


def test_batch_axis_is_dynamic(exported):
    _, out, _ = exported
    s = ort.InferenceSession(str(out / "decoder.onnx"), providers=["CPUExecutionProvider"])
    assert s.run(None, {"latents": np.zeros((5, 16, 8, 8), np.float32)})[0].shape == (5, 3, 64, 64)


def test_export_fails_above_the_tolerance(tmp_path):
    torch.manual_seed(0)
    with pytest.raises(AssertionError, match="differs from PyTorch"):
        ex.export(ModoWorldModel(WorldModelConfig()), tmp_path, tol=-1.0)


def test_demo_episodes(exported):
    wm = exported[0]
    eps = ex.demo_episodes(wm, n=1, horizon=12)
    e = eps[0]
    assert len(e["context_frames"]) == 4 and e["context_frames"][0].startswith("data:image/png;base64,")
    assert len(e["context_actions"]) == 3 and len(e["actions"]) == 9
    assert len(e["true_poses"]) == 10 and len(e["imagined_poses_pytorch"]) == 9
    assert len(e["true_poses"][0]) == 6 and len(e["target"]) == 3
