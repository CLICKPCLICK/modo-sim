# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Hybrid world model baseline: MuJoCo with deliberately mis-set friction plus a learned residual (issue #150).

The baseline sits between exact physics (the oracles) and a fully learned model. Its simulator is Modo's
Push-T scene with the block's table friction (joint friction loss and damping) scaled by ``friction_scale``
(default 0.5, a "slippery" mismatch), so on its own it predicts the wrong motion. A small MLP learns the
correction ``s_true(t+1) - s_sim(t+1)`` of the 11-D state after one mis-set step, from Modo episodes recorded
in the true physics.

The benchmark adapter (``HybridResidualWM``) is not privileged: it reads the starting pose from the last context
frame with the standard pose reader (velocities by finite difference over the last two frames), then steps the
mis-set simulator and adds the residual at every step.

    python -m modo_sim.neural.residual_dynamics train --data data/pusht_random --out runs/residual/residual.pt
    MODO_RESIDUAL_CKPT=runs/residual/residual.pt modo-eval --world-model modo_sim.neural.residual_dynamics:HybridResidualWM

A checkpoint with ``--no-residual`` behaviour (``use_residual=False``) gives the uncorrected mis-set simulator,
the reference the residual has to beat.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import mujoco
import numpy as np

from modo_sim.bench.world_model_api import WorldModelAPI
from modo_sim.checkpoints import load_checkpoint, save_checkpoint
from modo_sim.physics.mujoco_backend import MujocoBackend

T_JOINTS = ("t_x", "t_y", "t_yaw")
VEL = [2, 3, 8, 9, 10]
DT = 0.02


class MisSetSim:
    """Push-T physics with the block's table friction scaled by ``friction_scale``; state in and out is 11-D."""

    def __init__(self, friction_scale: float = 0.5, xml_path=None) -> None:
        self.b = MujocoBackend(xml_path=xml_path)
        m = self.b.model
        dofs = [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in T_JOINTS]
        m.dof_frictionloss[dofs] *= friction_scale
        m.dof_damping[dofs] *= friction_scale
        self.q, self.v = self.b._qpos_idx, self.b._dof_idx
        self.friction_scale = float(friction_scale)

    def set_state(self, s: np.ndarray) -> None:
        d, q, v = self.b.data, self.q, self.v
        mujoco.mj_resetData(self.b.model, d)
        d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]] = s[0], s[1]
        d.qpos[q["t_x"]], d.qpos[q["t_y"]], d.qpos[q["t_yaw"]] = s[4], s[5], np.arctan2(s[7], s[6])
        d.qvel[v["pusher_x"]], d.qvel[v["pusher_y"]] = s[2], s[3]
        d.qvel[v["t_x"]], d.qvel[v["t_y"]], d.qvel[v["t_yaw"]] = s[8], s[9], s[10]
        d.ctrl[0], d.ctrl[1] = s[0], s[1]
        mujoco.mj_forward(self.b.model, d)

    def state(self) -> np.ndarray:
        d, q, v = self.b.data, self.q, self.v
        yaw = d.qpos[q["t_yaw"]]
        return np.array([d.qpos[q["pusher_x"]], d.qpos[q["pusher_y"]], d.qvel[v["pusher_x"]], d.qvel[v["pusher_y"]],
                         d.qpos[q["t_x"]], d.qpos[q["t_y"]], np.cos(yaw), np.sin(yaw),
                         d.qvel[v["t_x"]], d.qvel[v["t_y"]], d.qvel[v["t_yaw"]]], np.float32)

    def step(self, s: np.ndarray, action: np.ndarray) -> np.ndarray:
        self.set_state(s)
        self.b.step(np.asarray(action, np.float64), mode="delta")
        return self.state()


def _torch():
    import torch
    from torch import nn
    return torch, nn


def build_mlp(hidden: int = 256):
    torch, nn = _torch()
    return nn.Sequential(nn.Linear(13, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 11))


def transitions(data: str | Path, sim: MisSetSim, max_episodes: int | None = None):
    """Inputs (state, action) (N, 13) and targets s_true(t+1) - s_sim(t+1) (N, 11) from Modo episodes."""
    X, Y = [], []
    for p in sorted(Path(data).glob("chunk_*/episode_*.npz"))[:max_episodes]:
        with np.load(p) as z:
            S, A = z["state"].astype(np.float32), z["action"].astype(np.float32)
        for t in range(len(A)):
            X.append(np.concatenate([S[t], A[t]]))
            Y.append(S[t + 1] - sim.step(S[t], A[t]))
    if not X:
        raise FileNotFoundError(f"no Modo episodes (chunk_*/episode_*.npz) under {data}")
    return np.array(X, np.float32), np.array(Y, np.float32)


def train(data, out, friction_scale: float = 0.5, steps: int = 3000, batch: int = 256, lr: float = 1e-3,
          max_episodes: int | None = None, seed: int = 0, val_fraction: float = 0.1, log=print) -> dict:
    """Fit the residual; saves ``out`` and returns the validation error with and without the residual."""
    torch, nn = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sim = MisSetSim(friction_scale)
    X, Y = transitions(data, sim, max_episodes)
    perm = rng.permutation(len(X))
    n_val = max(1, int(len(X) * val_fraction))
    val, tr = perm[:n_val], perm[n_val:]
    x_mu, x_sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    y_sd = Y[tr].std(0) + 1e-6
    Xt = torch.as_tensor((X - x_mu) / x_sd)
    Yt = torch.as_tensor(Y / y_sd)
    net = build_mlp()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    losses = []
    for i in range(steps):
        idx = torch.as_tensor(rng.choice(tr, size=min(batch, len(tr))))
        loss = nn.functional.mse_loss(net(Xt[idx]), Yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
        if (i + 1) % max(1, steps // 5) == 0:
            log(f"step {i + 1}/{steps} loss {np.mean(losses[-50:]):.4f}")
    with torch.no_grad():
        pred = net(Xt[val]).numpy() * y_sd
    err_sim = float(np.abs(Y[val]).mean())
    err_hybrid = float(np.abs(Y[val] - pred).mean())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint({"state_dict": net.state_dict(), "x_mu": x_mu, "x_sd": x_sd, "y_sd": y_sd,
                "friction_scale": friction_scale, "losses": losses,
                "val_mae_sim": err_sim, "val_mae_hybrid": err_hybrid}, out)
    log(f"validation mean |error| per state component: mis-set sim {err_sim:.5f}, hybrid {err_hybrid:.5f}")
    return {"val_mae_sim": err_sim, "val_mae_hybrid": err_hybrid, "losses": losses}


class HybridResidualWM(WorldModelAPI):
    """Mis-set MuJoCo + learned residual, started from the pose read from the last context frame."""

    name = "hybrid_residual"
    context = 2

    def __init__(self, ckpt: str | Path | None = None, use_residual: bool = True) -> None:
        torch, _ = _torch()
        ckpt = ckpt or os.environ.get("MODO_RESIDUAL_CKPT")
        if not ckpt:
            raise RuntimeError("set MODO_RESIDUAL_CKPT to a checkpoint made by "
                               "'python -m modo_sim.neural.residual_dynamics train'")
        st = load_checkpoint(ckpt)
        self.net = build_mlp()
        self.net.load_state_dict(st["state_dict"])
        self.net.eval()
        self.x_mu, self.x_sd, self.y_sd = (np.asarray(st[k], np.float32) for k in ("x_mu", "x_sd", "y_sd"))
        self.sim = MisSetSim(float(st["friction_scale"]))
        self.use_residual = use_residual
        if not use_residual:
            self.name = "misset_sim"

    def _residual(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        torch, _ = _torch()
        x = (np.concatenate([s, a]).astype(np.float32) - self.x_mu) / self.x_sd
        with torch.no_grad():
            return self.net(torch.as_tensor(x[None]))[0].numpy() * self.y_sd

    def reset(self, frames, actions, states=None):
        from modo_sim.bench.pose_reader import read_pose

        poses, prev = [], None
        for f in frames:
            prev = read_pose(np.asarray(f), prev)
            poses.append(prev)
        p = np.stack(poses)
        s = np.zeros(11, np.float32)
        s[[0, 1, 4, 5, 6, 7]] = p[-1]
        if len(p) >= 2:   # velocities from the last two read poses
            s[2:4] = (p[-1, :2] - p[-2, :2]) / DT
            s[8:10] = (p[-1, 2:4] - p[-2, 2:4]) / DT
            dyaw = np.arctan2(p[-1, 5], p[-1, 4]) - np.arctan2(p[-2, 5], p[-2, 4])
            s[10] = np.arctan2(np.sin(dyaw), np.cos(dyaw)) / DT
        self.s = s
        return p

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32).reshape(2), -1, 1)
        nxt = self.sim.step(self.s, a)
        if self.use_residual:
            nxt = nxt + self._residual(self.s, a)
        n = np.hypot(nxt[6], nxt[7])
        nxt[6:8] = nxt[6:8] / max(n, 1e-6)
        self.s = nxt.astype(np.float32)
        return self.s[[0, 1, 4, 5, 6, 7]].copy()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--friction-scale", type=float, default=0.5)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--max-episodes", type=int, default=None)
    a = p.parse_args(argv)
    train(a.data, a.out, a.friction_scale, a.steps, max_episodes=a.max_episodes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
