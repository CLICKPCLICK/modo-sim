# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Physics vs world-model rollouts of the scripted expert for the demo video."""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home/claude/modo-sim")
import numpy as np, gymnasium as gym, mujoco, torch
import modo_sim  # noqa
from modo_sim.experts import PushTExpert
from benchmarks.world_model_api import ModoWorldModelV0

KIT = [p for p in __import__('glob').glob('/root/.cache/huggingface/hub/models--clickpclick--modo-fidelity-kit/snapshots/*/world_model/wm.pt')][0]
H = 220


def run(seed, wm, render=False):
    env = gym.make("ModoPushT-v0", obs_mode="rgb_state")
    obs, _ = env.reset(seed=seed)
    b = env.unwrapped.backend
    ex = PushTExpert(b)
    frames, acts, true, hi = [obs["rgb"]], [], [], []
    for t in range(H):
        a = ex(obs); acts.append(np.asarray(a, np.float32))
        obs, _, term, trunc, info = env.step(a)
        frames.append(obs["rgb"])
        xy, yaw, _ = b.get_t_block_state(); p = b.get_proprio_state()[:2]
        true.append([p[0], p[1], xy[0], xy[1], np.cos(yaw), np.sin(yaw)])
        if render: hi.append(b.render_rgb(480, 480))
        if term or trunc: break
    K = wm.context
    wm.reset(np.array(frames[:K]), np.array(acts[:K - 1]))
    imag = [wm.step(a) for a in acts[K - 1:]]
    true = np.array(true)[K - 1:]
    imag = np.array(imag)
    err = np.linalg.norm(imag[:, 2:4] - true[:, 2:4], axis=1) * 100
    return dict(env=env, acts=acts, true=true, imag=imag, err=err, hi=hi[K - 1:] if render else None, K=K)


def render_pose(env, pose):
    b = env.unwrapped.backend; q = b._qpos_idx
    b.data.qpos[q["pusher_x"]], b.data.qpos[q["pusher_y"]] = pose[0], pose[1]
    b.data.qpos[q["t_x"]], b.data.qpos[q["t_y"]] = pose[2], pose[3]
    b.data.qpos[q["t_yaw"]] = np.arctan2(pose[5], pose[4])
    mujoco.mj_forward(b.model, b.data)
    return b.render_rgb(480, 480)


if __name__ == "__main__":
    wm = ModoWorldModelV0(KIT)
    res = []
    for s in range(12):
        r = run(s, wm); res.append((s, float(r["err"][min(100, len(r['err'])-1)]), float(r["err"][-1]), len(r["err"])))
        print(res[-1], flush=True)
    json.dump(res, open("/home/claude/video/seeds.json", "w"))
