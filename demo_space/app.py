# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Modo demo: run one robot policy in real MuJoCo physics and inside a learned world model.

The same policy pushes the T-block twice from the same start: once in MuJoCo, once inside
Modo World Model v0, where it only sees what the world model imagines. The two videos and
coverage curves show where the world model's imagination drifts from physics, which is
what the Modo Fidelity Benchmark measures over many seeds and policies.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Hugging Face Spaces have no GPU, so render with OSMesa there.
os.environ.setdefault("MUJOCO_GL", "osmesa" if os.environ.get("SPACE_ID") else "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import gradio as gr
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

REPO_URL = "https://github.com/CLICKPCLICK/modo-sim"
KIT = "clickpclick/modo-fidelity-kit"
HORIZON = 150
CONTEXT_SIZE = 256


def _repo_root() -> Path:
    """The modo-sim source tree (for benchmarks/ and examples/, which are not in the wheel)."""
    here = Path(__file__).resolve().parent.parent
    if (here / "benchmarks" / "fidelity.py").exists():
        return here
    clone = Path(tempfile.gettempdir()) / "modo-sim"
    if not (clone / "benchmarks" / "fidelity.py").exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(clone)], check=True)
    return clone


ROOT = _repo_root()
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "examples")]

from fidelity import (  # noqa: E402
    DiffusionPolicyWrapper,
    ExpertPolicy,
    HoldPolicy,
    RandomPolicy,
    run_ground_truth,
    run_imagined,
)
from world_model_api import ModoWorldModelV0  # noqa: E402

from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402

WM = ModoWorldModelV0(hf_hub_download(KIT, "world_model/wm.pt"))
BACKEND = MujocoBackend()
POLICIES = {
    "Scripted expert": lambda: ExpertPolicy(0.0),
    "Diffusion Policy, fully trained (100k steps)": lambda: DiffusionPolicyWrapper(
        Path(hf_hub_download(KIT, "policies/dp_pusht_state_step100000.pt"))),
    "Diffusion Policy, early checkpoint (10k steps)": lambda: DiffusionPolicyWrapper(
        Path(hf_hub_download(KIT, "policies/dp_pusht_state_step10000.pt"))),
    "Random motion": RandomPolicy,
    "Hold still": HoldPolicy,
}
_cache: dict = {}


def _policy(name: str):
    if name not in _cache:
        _cache[name] = POLICIES[name]()
    return _cache[name]


def _render_pose(pose: np.ndarray, size: int) -> np.ndarray:
    """Draw the scene with the pusher and T-block at an imagined pose."""
    d, q = BACKEND.data, BACKEND._qpos_idx
    d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = pose[0], pose[1]
    d.qpos[q["t_x"]], d.qpos[q["t_y"]] = pose[2], pose[3]
    d.qpos[q["t_yaw"]] = np.arctan2(pose[5], pose[4])
    mujoco.mj_forward(BACKEND.model, d)
    return BACKEND.render_rgb(size, size)


def _label(img: np.ndarray, text: str, cov: float) -> np.ndarray:
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, im.width, 22], fill=(20, 20, 20))
    draw.text((6, 5), f"{text}   coverage {cov:.0%}", fill=(255, 255, 255))
    return np.asarray(im)


def simulate(policy_name: str, seed: int):
    """Run one policy from one seed in physics and in the world model.

    Returns the side-by-side MP4 path and the real and imagined coverage curves.
    """
    seed = int(seed)
    policy = _policy(policy_name)
    K = WM.context

    # 1) Real physics, with frames rendered at display size.
    states, frames, pos_actions, deltas, gt_cov = run_ground_truth(policy, seed, HORIZON, K, matched=True,
                                                                    backend=BACKEND)
    # 2) The same policy inside the world model, starting from the same real context frames.
    poses, wm_cov_tail = run_imagined(policy, WM, states, frames, pos_actions, seed, HORIZON, BACKEND,
                                      gt_deltas=deltas)
    wm_cov = np.concatenate([gt_cov[:K], wm_cov_tail])

    # Real frames are re-rendered at display size from the true states.
    real = [_render_pose(s[[0, 1, 4, 5, 6, 7]], CONTEXT_SIZE) for s in states]
    imag = [_render_pose(states[t][[0, 1, 4, 5, 6, 7]] if t < K else poses[t], CONTEXT_SIZE)
            for t in range(len(states))]
    video = [np.concatenate([_label(r, "Real MuJoCo", gt_cov[t]), np.full((CONTEXT_SIZE, 6, 3), 255, np.uint8),
                             _label(m, "World model imagines", wm_cov[t])], axis=1)
             for t, (r, m) in enumerate(zip(real, imag))]
    out = Path(tempfile.mkdtemp()) / f"modo_{seed}.mp4"
    imageio.mimwrite(out, video, fps=25, codec="libx264", quality=7, macro_block_size=2)
    return str(out), np.asarray(gt_cov, float), np.asarray(wm_cov, float)


def run(policy_name: str, seed: int):
    out, gt_cov, wm_cov = simulate(policy_name, seed)

    t = np.arange(len(gt_cov)) * BACKEND.dt * 10
    fig, ax = plt.subplots(figsize=(6, 3), dpi=110)
    ax.plot(t, gt_cov, color="#2a6fdb", lw=2, label="Real MuJoCo")
    ax.plot(t, wm_cov, color="#e8743b", lw=2, label="World model")
    ax.axhline(0.95, color="#888", lw=1, ls=":")
    ax.text(t[0], 0.955, "success (95%)", ha="left", va="bottom", fontsize=8, color="#666")
    ax.set(xlabel="seconds", ylabel="target coverage", ylim=(0, 1.05))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()

    gap = abs(float(gt_cov[-1]) - float(wm_cov[-1]))
    summary = (
        f"**Final coverage:** real **{gt_cov[-1]:.0%}**, world model **{wm_cov[-1]:.0%}** "
        f"(gap {gap:.0%}).  \n"
        f"**Success (coverage at least 95% at any step):** real {'yes' if gt_cov.max() >= 0.95 else 'no'}, "
        f"world model {'yes' if wm_cov.max() >= 0.95 else 'no'}."
    )
    return out, fig, summary


INTRO = """
# Modo: does a world model see what physics sees?

Pick a policy and a start seed. The policy pushes the T-block onto the green target for 3 seconds,
**once in real MuJoCo physics** (left) and **once inside Modo World Model v0** (right), where every
observation the policy gets is the world model's own prediction. Both start from the same two real frames.

Where the right video drifts from the left, the world model is wrong. The
[Modo Fidelity Benchmark](https://github.com/CLICKPCLICK/modo-sim/blob/main/benchmarks/LEADERBOARD.md)
repeats this over many seeds and policies and asks whether the world model still **ranks** the policies
the way physics does.
"""

FOOTER = """
Code: [github.com/CLICKPCLICK/modo-sim](https://github.com/CLICKPCLICK/modo-sim) ·
Policies and world model: [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit) ·
`pip install modo-sim`. One run takes about 20 to 60 seconds on this free CPU.
"""

with gr.Blocks(title="Modo: world model vs physics") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        policy_in = gr.Dropdown(list(POLICIES), value="Diffusion Policy, fully trained (100k steps)", label="Policy")
        seed_in = gr.Slider(0, 999, value=7, step=1, label="Start seed")
        go = gr.Button("Run", variant="primary")
    video_out = gr.Video(label="Same policy, real vs imagined", autoplay=True)
    with gr.Row():
        plot_out = gr.Plot(label="Coverage over time")
        text_out = gr.Markdown()
    gr.Markdown(FOOTER)
    go.click(run, [policy_in, seed_in], [video_out, plot_out, text_out])

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
