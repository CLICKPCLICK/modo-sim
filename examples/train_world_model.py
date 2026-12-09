# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train Modo World Model v0 on ``pusht_random`` and measure it against MuJoCo.

Stages:
  1. autoencoder + state probe   (64x64 frames <-> 16x8x8 latents; latent -> pose)
  2. latent dynamics             (context noise + multi-step unrolling)
  3. evaluation on held-out episodes, using MuJoCo's exact states as ground truth:
     * open-loop rollouts: T-block position error (cm), yaw error (deg), PSNR vs horizon
     * action-shuffle test (Hansen & Wang, 2026): rollout error with shuffled actions
       divided by error with the true actions; a ratio near 1 means the model ignores actions

Usage (Kaggle T4 for the full run; a CPU works with small --episodes/--steps):
    hf download clickpclick/modo-pusht --repo-type dataset --include "pusht_random/*" --local-dir data
    python examples/train_world_model.py --data data/pusht_random --episodes 3000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from modo_sim.data import load_episode
from modo_sim.neural.world_model import ModoWorldModel, WorldModelConfig, preprocess_frames, to_tensor, to_uint8


def build_cache(data_dir: Path, n_episodes: int, size: int, cache: Path) -> dict:
    if cache.exists():
        d = dict(np.load(cache))
        if int(d["n_episodes"]) >= n_episodes:
            return d
    frames, states, actions, starts = [], [], [], []
    n = 0
    for path in sorted(data_dir.glob("chunk_*/episode_*.npz"))[:n_episodes]:
        ep = load_episode(path)
        starts.append(sum(len(f) for f in frames))
        frames.append(preprocess_frames(ep["rgb"], size))
        states.append(ep["state"].astype(np.float32))
        a = ep["action"].astype(np.float32)
        actions.append(np.concatenate([a, np.zeros((1, a.shape[1]), np.float32)]))  # pad: no action after last frame
        n += 1
    d = {"frames": np.concatenate(frames), "states": np.concatenate(states), "actions": np.concatenate(actions),
         "starts": np.array(starts + [sum(len(f) for f in frames)]), "n_episodes": np.array(n)}
    np.savez(cache, **d)
    return d


def split(d: dict, n_val: int):
    starts = d["starts"]
    n_ep = len(starts) - 1
    val_eps = list(range(n_ep - n_val, n_ep))
    train_eps = list(range(0, n_ep - n_val))
    return train_eps, val_eps


def windows(d: dict, eps: list[int], length: int) -> np.ndarray:
    """Start indices of all windows of ``length`` consecutive frames inside one episode."""
    idx = []
    for e in eps:
        s, t = d["starts"][e], d["starts"][e + 1]
        idx.extend(range(s, t - length + 1))
    return np.array(idx)


def train_autoencoder(model, d, train_eps, args):
    frame_idx = windows(d, train_eps, 1)
    frames = torch.from_numpy(d["frames"])
    states = torch.from_numpy(d["states"])
    params = list(model.encoder.parameters()) + list(model.decoder.parameters()) + list(model.probe.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-5)
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    for step in range(1, args.ae_steps + 1):
        b = rng.choice(frame_idx, args.batch)
        x = to_tensor(frames[b]).to(args.device)
        z = model.encoder(x)
        rec = model.decoder(z)
        loss_rec = F.mse_loss(rec, x) + 0.5 * F.l1_loss(rec, x)
        loss_probe = F.mse_loss(model.probe(z), model.pose_target(states[b].to(args.device)))
        loss = loss_rec + args.probe_weight * loss_probe
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % args.log_every == 0 or step == args.ae_steps:
            print(f"  [AE] step {step}/{args.ae_steps} rec {loss_rec.item():.4f} probe {loss_probe.item():.4f} "
                  f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)


@torch.no_grad()
def encode_all(model, d, args) -> torch.Tensor:
    model.eval()
    out = []
    frames = d["frames"]
    for i in range(0, len(frames), 512):
        out.append(model.encoder(to_tensor(frames[i:i + 512]).to(args.device)).cpu())
    model.train()
    return torch.cat(out)


def train_dynamics(model, d, latents, train_eps, args):
    K, U = model.cfg.context, args.unroll
    starts = windows(d, train_eps, K + U)
    actions = torch.from_numpy(d["actions"])
    states = torch.from_numpy(d["states"])
    for p in model.probe.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.dynamics.parameters(), lr=3e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.dyn_steps)
    rng = np.random.default_rng(args.seed + 1)
    ar = torch.arange(K + U)
    t0 = time.perf_counter()
    for step in range(1, args.dyn_steps + 1):
        b = torch.from_numpy(rng.choice(starts, args.batch))
        idx = b[:, None] + ar[None]                                   # (B, K+U)
        z = latents[idx].to(args.device)                              # (B, K+U, C, H, W)
        a = actions[idx].to(args.device)                              # action after each frame
        s = states[idx].to(args.device)
        ctx = z[:, :K]
        sigma = torch.rand(ctx.shape[0], 1, 1, 1, 1, device=args.device) * args.ctx_noise
        ctx = (ctx + sigma * torch.randn_like(ctx)).clamp(-1, 1)
        loss_lat, loss_pose = 0.0, 0.0
        for u in range(U):
            z_pred = model.dynamics(ctx, a[:, u:u + K])
            loss_lat = loss_lat + F.mse_loss(z_pred, z[:, K + u])
            loss_pose = loss_pose + F.mse_loss(model.probe(z_pred), model.pose_target(s[:, K + u]))
            ctx = torch.cat([ctx[:, 1:], z_pred[:, None]], 1)
        loss = (loss_lat + args.probe_weight * loss_pose) / U
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.dynamics.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0 or step == args.dyn_steps:
            print(f"  [DYN] step {step}/{args.dyn_steps} latent {loss_lat.item() / U:.5f} pose {loss_pose.item() / U:.5f} "
                  f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)


@torch.no_grad()
def evaluate(model, d, latents, val_eps, args) -> dict:
    """Open-loop rollouts on held-out episodes, scored with MuJoCo ground truth."""
    model.eval()
    K, H = model.cfg.context, args.horizon
    starts = windows(d, val_eps, K + H)
    rng = np.random.default_rng(123)
    b = torch.from_numpy(rng.choice(starts, min(args.eval_windows, len(starts)), replace=False))
    idx = b[:, None] + torch.arange(K + H)[None]
    z = latents[idx].to(args.device)
    a = torch.from_numpy(d["actions"])[idx].to(args.device)
    s = torch.from_numpy(d["states"])[idx]
    gt_frames = to_tensor(torch.from_numpy(d["frames"])[idx[:, K:]].flatten(0, 1))

    def run(actions):
        zr = model.rollout(z[:, :K], actions[:, :K - 1], actions[:, K - 1:K - 1 + H])
        return zr, model.read_pose(zr).cpu()

    zr, pose = run(a)
    true = s[:, K:, :][..., [0, 1, 4, 5, 6, 7]]
    t_err_cm = (pose[..., 2:4] - true[..., 2:4]).norm(dim=-1) * 100           # (B, H)
    yaw_p = torch.atan2(pose[..., 5], pose[..., 4])
    yaw_t = torch.atan2(true[..., 5], true[..., 4])
    yaw_err = torch.rad2deg((yaw_p - yaw_t + np.pi) % (2 * np.pi) - np.pi).abs()
    pusher_err_cm = (pose[..., 0:2] - true[..., 0:2]).norm(dim=-1) * 100
    rec = model.decoder(zr.flatten(0, 1)).cpu()
    mse = ((rec - gt_frames) ** 2).flatten(1).mean(1).view(len(b), H)
    psnr = 10 * torch.log10(4.0 / mse.clamp_min(1e-10))  # images in [-1, 1]

    # Tokenizer round trip (no dynamics): how well the probe reads true frames
    pose_rt = model.read_pose(z[:, K:]).cpu()
    rt_err_cm = (pose_rt[..., 2:4] - true[..., 2:4]).norm(dim=-1) * 100

    # Action-shuffle test: permute the action sequences across the batch
    perm = torch.randperm(len(b), generator=torch.Generator().manual_seed(0))
    zr_s, _ = run(a[perm])
    err_true = ((zr - z[:, K:]) ** 2).flatten(2).mean(-1)
    err_shuf = ((zr_s - z[:, K:]) ** 2).flatten(2).mean(-1)
    h10 = min(10, H)
    shuffle_ratio = (err_shuf[:, :h10].mean() / err_true[:, :h10].mean().clamp_min(1e-12)).item()

    def at(x, h):
        return float(x[:, h - 1].mean())

    hs = [h for h in (1, 5, 10, 25, 50, 100) if h <= H]
    res = {
        "horizons": hs,
        "t_block_pos_err_cm": [at(t_err_cm, h) for h in hs],
        "t_block_yaw_err_deg": [at(yaw_err, h) for h in hs],
        "pusher_pos_err_cm": [at(pusher_err_cm, h) for h in hs],
        "psnr_db": [at(psnr, h) for h in hs],
        "probe_roundtrip_t_err_cm": float(rt_err_cm.mean()),
        "action_shuffle_ratio_h10": shuffle_ratio,
        "n_windows": int(len(b)),
    }
    # Side-by-side GIF of the first rollouts: ground truth (top) vs imagination (bottom)
    try:
        from PIL import Image
        n_show = min(4, len(b))
        gt = to_uint8(gt_frames.view(len(b), H, 3, 64, 64)[:n_show].flatten(0, 1)).reshape(n_show, H, 64, 64, 3)
        im = to_uint8(rec.view(len(b), H, 3, 64, 64)[:n_show].flatten(0, 1)).reshape(n_show, H, 64, 64, 3)
        frames = []
        for t in range(H):
            top = np.concatenate(list(gt[:, t]), axis=1)
            bot = np.concatenate(list(im[:, t]), axis=1)
            frames.append(Image.fromarray(np.concatenate([top, bot], 0)).resize((n_show * 128, 256), Image.NEAREST))
        frames[0].save(args.out / "rollouts.gif", save_all=True, append_images=frames[1:], duration=60, loop=0)
    except Exception as exc:  # GIF is a nice-to-have
        print("GIF skipped:", exc)
    model.train()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Train and evaluate Modo World Model v0.")
    p.add_argument("--data", type=Path, default=Path("data/pusht_random"))
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--val-episodes", type=int, default=50)
    p.add_argument("--ae-steps", type=int, default=20000)
    p.add_argument("--dyn-steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--unroll", type=int, default=4)
    p.add_argument("--ctx-noise", type=float, default=0.1)
    p.add_argument("--probe-weight", type=float, default=1.0)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--eval-windows", type=int, default=256)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--dyn-width", type=int, default=128)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("runs/world_model"))
    p.add_argument("--resume-ae", type=Path, default=None, help="Skip stage 1 and load this checkpoint.")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    t0 = time.perf_counter()
    d = build_cache(args.data, args.episodes, 64, args.out / "cache_64.npz")
    train_eps, val_eps = split(d, args.val_episodes)
    print(f"Frames {len(d['frames']):,} from {len(d['starts']) - 1} episodes "
          f"({len(train_eps)} train / {len(val_eps)} held-out); cache {(time.perf_counter() - t0) / 60:.1f} min")

    cfg = WorldModelConfig(width=args.width, dyn_width=args.dyn_width)
    model = ModoWorldModel(cfg).to(args.device)
    print(f"Params: AE {sum(p.numel() for p in [*model.encoder.parameters(), *model.decoder.parameters()]) / 1e6:.2f}M, "
          f"dynamics {sum(p.numel() for p in model.dynamics.parameters()) / 1e6:.2f}M")
    if args.resume_ae:
        model.load_state_dict(ModoWorldModel.load(args.resume_ae, args.device).state_dict())
    else:
        train_autoencoder(model, d, train_eps, args)
        model.save(args.out / "wm_ae.pt")
    latents = encode_all(model, d, args)
    train_dynamics(model, d, latents, train_eps, args)
    model.save(args.out / "wm.pt", args={k: str(v) for k, v in vars(args).items()})

    res = evaluate(model, d, latents, val_eps, args)
    res["minutes"] = (time.perf_counter() - t0) / 60
    (args.out / "wm_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
