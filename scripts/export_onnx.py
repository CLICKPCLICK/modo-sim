# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Export the kit world model (World Model v0) to ONNX for a browser demo, with a numerical check (#264).

The kit's reference world model (``clickpclick/modo-fidelity-kit``, ``world_model/wm.pt``, a
``modo_sim.neural.world_model.ModoWorldModel``) is written as four ONNX graphs, so a page can run it with
onnxruntime-web and no server:

| File | Input | Output |
|---|---|---|
| ``encoder.onnx`` | ``frames`` (N, 3, 64, 64), float in [-1, 1] | ``latents`` (N, 16, 8, 8) |
| ``dynamics.onnx`` | ``z_ctx`` (B, 4, 16, 8, 8), ``a_ctx`` (B, 4, 2) delta actions | ``z_next`` (B, 16, 8, 8) |
| ``pose.onnx`` | ``latents`` (N, 16, 8, 8) | ``pose`` (N, 6): pusher x, y, block x, y, cos, sin (metres) |
| ``decoder.onnx`` | ``latents`` (N, 16, 8, 8) | ``frames`` (N, 3, 64, 64), float, about [-1, 1] |

``pose.onnx`` is the model's own state probe (``read_pose``, scale included); it is the "pose reader" of this
world model. Frames are the 128 x 128 ``top_cam`` frames averaged over 2 x 2 blocks to 64 x 64, then
``x / 127.5 - 1`` (``preprocess_frames`` and ``to_tensor``).

Every graph is run with onnxruntime on random inputs and compared with PyTorch; the largest absolute difference
of each is written to ``manifest.json`` and the export fails if any is above ``--tol`` (default 1e-4).

``--episodes N`` also writes ``episodes.json`` for the demo: N recorded Push-T episodes (the scripted planner,
start seeds 0 to N-1) with the four 64 x 64 context frames as PNG,
the delta actions, the true MuJoCo poses and the poses PyTorch imagines from the same context and actions, so the
page can show recorded physics next to the imagined episode and check its own ONNX rollout.

    python scripts/export_onnx.py --out onnx_kit                       # downloads the kit world model
    python scripts/export_onnx.py --checkpoint wm.pt --out onnx_kit --episodes 3
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

KIT_REPO, KIT_FILE = "clickpclick/modo-fidelity-kit", "world_model/wm.pt"
OPSET = 17


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graphs(wm):
    """The four modules to export with example inputs, input names and output names."""
    import torch

    cfg = wm.cfg
    C, H = cfg.latent_channels, cfg.image_size // 8

    class Pose(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.probe = wm.probe
            self.register_buffer("scale", wm.pose_scale.clone())

        def forward(self, latents):
            return self.probe(latents) * self.scale

    g = torch.Generator().manual_seed(0)
    lat = torch.rand(2, C, H, H, generator=g) * 2 - 1
    return {
        "encoder": (wm.encoder, (torch.rand(2, 3, cfg.image_size, cfg.image_size, generator=g) * 2 - 1,),
                    ["frames"], ["latents"]),
        "dynamics": (wm.dynamics, (torch.rand(2, cfg.context, C, H, H, generator=g) * 2 - 1,
                                   torch.rand(2, cfg.context, cfg.action_dim, generator=g) * 2 - 1),
                     ["z_ctx", "a_ctx"], ["z_next"]),
        "pose": (Pose().eval(), (lat,), ["latents"], ["pose"]),
        "decoder": (wm.decoder, (lat,), ["latents"], ["frames"]),
    }


def export(wm, out: str | Path, tol: float = 1e-4, source: dict | None = None) -> dict:
    """Write the four ONNX graphs and ``manifest.json`` to ``out``; raise if ONNX and PyTorch differ by > tol."""
    import onnxruntime as ort
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    wm = wm.eval()
    files, checks = {}, {}
    for name, (mod, args, ins, outs) in graphs(wm).items():
        path = out / f"{name}.onnx"
        dyn = {k: {0: "batch"} for k in ins + outs}
        with torch.no_grad():
            torch.onnx.export(mod, args, str(path), input_names=ins, output_names=outs, dynamic_axes=dyn,
                              opset_version=OPSET, dynamo=False)
            ref = mod(*args).numpy()
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = sess.run(None, {k: a.numpy() for k, a in zip(ins, args)})[0]
        err = float(np.abs(got - ref).max())
        checks[name] = err
        files[name] = {"file": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size,
                       "inputs": {k: list(a.shape) for k, a in zip(ins, args)}, "outputs": outs}
    cfg = wm.cfg
    manifest = {
        "model": "Modo World Model v0 (kit)", "source": source or {}, "opset": OPSET,
        "config": {"image_size": cfg.image_size, "latent_channels": cfg.latent_channels, "context": cfg.context,
                   "action_dim": cfg.action_dim},
        "preprocess": "128x128 top_cam frame -> mean over 2x2 blocks -> 64x64 -> x / 127.5 - 1, NCHW",
        "actions": "delta actions, 1.0 = 2 cm per 20 ms step; a_ctx[k] is the action after context frame k",
        "pose": ["pusher_x", "pusher_y", "t_x", "t_y", "cos_yaw", "sin_yaw"],
        "graphs": files, "max_abs_diff_vs_pytorch": checks, "tolerance": tol,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    bad = {k: v for k, v in checks.items() if not v <= tol}
    if bad:
        raise AssertionError(f"ONNX differs from PyTorch by more than {tol}: {bad}")
    return manifest


def _png(frame: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def demo_episodes(wm, n: int = 3, horizon: int = 200, first_seed: int = 0, policy: tuple = ("expert", 0.0)) -> list:
    """Recorded episodes for the page: context frames, delta actions, true poses and PyTorch's imagined poses."""
    import torch

    from modo_sim.bench.policies import make_policy
    from modo_sim.bench.protocol import run_ground_truth
    from modo_sim.bench.world_model_api import POSE_IDX
    from modo_sim.neural.world_model import preprocess_frames, to_tensor
    from modo_sim.physics.mujoco_backend import MujocoBackend

    K = wm.cfg.context
    backend = MujocoBackend()
    eps = []
    for k in range(n):
        seed = first_seed + k
        pol = make_policy(policy)
        s, f, _, d, cov = run_ground_truth(pol, seed, horizon, K, False, backend, n_frames=K)
        ctx = preprocess_frames(np.asarray(f[:K]), wm.cfg.image_size)
        with torch.no_grad():
            z = wm.encoder(to_tensor(ctx))[None]
            fut = torch.as_tensor(np.asarray(d[K - 1:], np.float32))[None]
            zs = wm.rollout(z, torch.as_tensor(np.asarray(d[:K - 1], np.float32))[None], fut)
            imagined = wm.read_pose(zs[0]).numpy()
        true = np.asarray(s, np.float32)[:, POSE_IDX]
        txy, tyaw = backend.get_target_pose()
        eps.append({"seed": seed, "policy": pol.name,
                    "target": [round(float(txy[0]), 5), round(float(txy[1]), 5), round(float(tyaw), 5)],
                    "context_frames": [_png(x) for x in ctx],
                    "context_actions": np.round(d[:K - 1], 6).tolist(), "actions": np.round(d[K - 1:], 6).tolist(),
                    "true_poses": np.round(true[K - 1:], 5).tolist(), "true_coverage": np.round(cov[K - 1:], 4).tolist(),
                    "imagined_poses_pytorch": np.round(imagined, 5).tolist()})
    return eps


def load_kit(checkpoint: str | None):
    from modo_sim.neural.world_model import ModoWorldModel

    if checkpoint:
        return ModoWorldModel.load(checkpoint), {"checkpoint": Path(checkpoint).name,
                                                 "sha256": _sha256(Path(checkpoint))}
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(KIT_REPO, KIT_FILE)
    rev = Path(path).parent.parent.name
    return ModoWorldModel.load(path), {"repo": KIT_REPO, "file": KIT_FILE, "revision": rev,
                                       "sha256": _sha256(Path(path))}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", default=None, help=f"ModoWorldModel checkpoint (default: {KIT_REPO}/{KIT_FILE})")
    p.add_argument("--out", required=True, help="output folder for the .onnx files and manifest.json")
    p.add_argument("--tol", type=float, default=1e-4, help="largest allowed |ONNX - PyTorch| (default 1e-4)")
    p.add_argument("--episodes", type=int, default=0, help="also write episodes.json with this many demo episodes")
    p.add_argument("--horizon", type=int, default=200)
    a = p.parse_args(argv)
    wm, source = load_kit(a.checkpoint)
    man = export(wm, a.out, a.tol, source)
    for k, v in man["max_abs_diff_vs_pytorch"].items():
        print(f"{k:9s} max |ONNX - PyTorch| = {v:.2e}")
    if a.episodes:
        eps = demo_episodes(wm, a.episodes, a.horizon)
        note = ("true_poses[0] is the last context frame; imagined_poses_pytorch[i] and actions[i] lead to "
                "true_poses[i + 1]")
        (Path(a.out) / "episodes.json").write_text(json.dumps({"source": source, "note": note, "episodes": eps})
                                                    + "\n")
        print(f"wrote {len(eps)} demo episodes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
