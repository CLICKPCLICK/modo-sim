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
    python training/train_world_model.py --data data/pusht_random --episodes 3000
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from modo_sim.data import load_episode
from modo_sim.neural.world_model import (
    TASKS,
    ModoWorldModel,
    WorldModelConfig,
    preprocess_frames,
    to_tensor,
    to_uint8,
)
from modo_sim.seeding import seed_everything


CACHE_SCHEMA = 2  # bump when the cache layout or the preprocessing changes


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_manifest(paths: list[Path], size: int) -> dict:
    """What a cache was built from: every episode file in order, with its SHA-256, plus the preprocessing.

    Two different data mixtures, the same files in another order, or a file whose content changed (even at
    the same size) give different manifests.
    """
    return {"schema": CACHE_SCHEMA, "image_size": int(size), "preprocess": "preprocess_frames, uint8",
            "episodes": [[f"{p.parent.parent.name}/{p.parent.name}/{p.name}", _sha256(p)] for p in paths]}


def build_cache(data_dir: Path, n_episodes: int, size: int, cache: Path,
                extra_dir: Path | None = None, n_extra: int = 0, rebuild: bool = False) -> dict:
    """Downsample episodes into one array file.

    ``extra_dir`` episodes (e.g. expert demos) are placed *first*, so the held-out
    episodes, taken from the end, always come from ``data_dir``. An existing cache is reused only if
    its manifest (``cache_manifest``) matches exactly; otherwise it is rebuilt. Before 0.8.1 a cache was
    reused whenever it held at least as many episodes, which could silently load another data mixture.
    """
    paths = sorted(data_dir.glob("chunk_*/episode_*.npz"))[:n_episodes]
    if extra_dir is not None and n_extra:
        paths = sorted(extra_dir.glob("chunk_*/episode_*.npz"))[:n_extra] + paths
    if not paths:
        raise FileNotFoundError(f"no episodes found in {data_dir}" + (f" or {extra_dir}" if extra_dir else ""))
    manifest = cache_manifest(paths, size)
    key = json.dumps(manifest, sort_keys=True)
    if cache.exists() and not rebuild:
        d = dict(np.load(cache))
        if "manifest" in d and str(d["manifest"]) == key:
            return d
        print(f"cache {cache} was built from other data or settings: rebuilding")
    frames, states, actions, starts = [], [], [], []
    for path in paths:
        ep = load_episode(path)
        starts.append(sum(len(f) for f in frames))
        frames.append(preprocess_frames(ep["rgb"], size))
        states.append(ep["state"].astype(np.float32))
        a = ep["action"].astype(np.float32)
        actions.append(np.concatenate([a, np.zeros((1, a.shape[1]), np.float32)]))  # pad: no action after last frame
    d = {"frames": np.concatenate(frames), "states": np.concatenate(states), "actions": np.concatenate(actions),
         "starts": np.array(starts + [sum(len(f) for f in frames)]), "n_episodes": np.array(len(paths)),
         "manifest": np.array(key)}
    tmp = cache.with_name(cache.stem + ".tmp.npz")
    np.savez(tmp, **d)
    tmp.replace(cache)  # atomic: a crash never leaves a half-written cache under the real name
    (cache.parent / (cache.stem + "_manifest.json")).write_text(json.dumps(manifest, indent=1))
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
    if model.cfg.velocity_head:
        params += list(model.vel_probe.parameters())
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
        if model.cfg.velocity_head:
            loss = loss + args.velocity_weight * F.mse_loss(model.vel_probe(z),
                                                            model.velocity_target(states[b].to(args.device)))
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
    if model.cfg.velocity_head:
        for p in model.vel_probe.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(model.dynamics.parameters(), lr=3e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.dyn_steps)
    rng = np.random.default_rng(args.seed + 1)
    ar = torch.arange(K + U)
    t0 = time.perf_counter()
    first = 1
    state_path = args.out / "dyn_state.pt"
    every = getattr(args, "dyn_ckpt_every", 0)
    if every and state_path.exists():
        # Resume an interrupted dynamics stage: weights, optimiser, schedule and both RNGs, so the run continues
        # exactly where it stopped (a session limit, for example) instead of starting again.
        from modo_sim.checkpoints import load_resume_state

        st = load_resume_state(state_path, map_location=args.device)
        model.dynamics.load_state_dict(st["dynamics"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        if torch.cuda.is_available() and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        first = int(st["step"]) + 1
        print(f"  [DYN] resumed at step {first} from {state_path}", flush=True)
    for step in range(first, args.dyn_steps + 1):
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
            if model.cfg.velocity_head:
                loss_pose = loss_pose + args.velocity_weight * F.mse_loss(
                    model.vel_probe(z_pred), model.velocity_target(s[:, K + u]))
            ctx = torch.cat([ctx[:, 1:], z_pred[:, None]], 1)
        loss = (loss_lat + args.probe_weight * loss_pose) / U
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.dynamics.parameters(), 1.0)
        opt.step()
        sched.step()
        if every and (step % every == 0) and step < args.dyn_steps:
            tmp = state_path.with_suffix(".tmp")
            torch.save({"step": step, "dynamics": model.dynamics.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp)
            tmp.replace(state_path)
            if step == int(os.environ.get("MODO_DYN_STOP_AT", "0")):   # tests: stop as a session limit would
                print(f"  [DYN] stopped after step {step} (MODO_DYN_STOP_AT)", flush=True)
                raise SystemExit(3)
        if step % args.log_every == 0 or step == args.dyn_steps:
            print(f"  [DYN] step {step}/{args.dyn_steps} latent {loss_lat.item() / U:.5f} pose {loss_pose.item() / U:.5f} "
                  f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)


@torch.no_grad()
def evaluate(model, d, latents, val_eps, args) -> dict:
    """Open-loop rollouts on held-out episodes, scored with MuJoCo ground truth.

    Processed in small batches so it fits in a few GB of RAM.
    """
    model.eval()
    K, H = model.cfg.context, args.horizon
    starts = windows(d, val_eps, K + H)
    rng = np.random.default_rng(123)
    chosen = torch.from_numpy(rng.choice(starts, min(args.eval_windows, len(starts)), replace=False))
    perm = torch.randperm(len(chosen), generator=torch.Generator().manual_seed(0))
    frames_all = torch.from_numpy(d["frames"])
    actions_all = torch.from_numpy(d["actions"])
    states_all = torch.from_numpy(d["states"])
    t_err, yaw_err, p_err, psnr, rt_err, e_true, e_shuf = [], [], [], [], [], [], []
    task = TASKS[model.cfg.task]
    pusht = model.cfg.task == "pusht"
    (g0, g1), (o0, o1) = task["agent"], task["object"]
    gif_gt, gif_im = None, None
    for i in range(0, len(chosen), 32):
        b = chosen[i:i + 32]
        idx = b[:, None] + torch.arange(K + H)[None]
        z = latents[idx].to(args.device)
        a = actions_all[idx].to(args.device)
        a_shuf = actions_all[chosen[perm[i:i + 32]][:, None] + torch.arange(K + H)[None]].to(args.device)
        true = states_all[idx][:, K:][..., model.cfg.pose_idx]
        zr = model.rollout(z[:, :K], a[:, :K - 1], a[:, K - 1:K - 1 + H])
        pose = model.read_pose(zr).cpu()
        t_err.append((pose[..., o0:o1] - true[..., o0:o1]).norm(dim=-1) * 100)
        if pusht:
            yp, yt = torch.atan2(pose[..., 5], pose[..., 4]), torch.atan2(true[..., 5], true[..., 4])
        else:  # cube yaw from the quaternion (w, x, y, z)
            yp = 2 * torch.atan2(pose[..., 10], pose[..., 7])
            yt = 2 * torch.atan2(true[..., 10], true[..., 7])
        yaw_err.append(torch.rad2deg((yp - yt + np.pi) % (2 * np.pi) - np.pi).abs())
        p_err.append((pose[..., g0:g1] - true[..., g0:g1]).norm(dim=-1) * 100)
        gt = to_tensor(frames_all[idx[:, K:]].flatten(0, 1))
        rec = model.decoder(zr.flatten(0, 1)).cpu()
        mse = ((rec - gt) ** 2).flatten(1).mean(1).view(len(b), H)
        psnr.append(10 * torch.log10(4.0 / mse.clamp_min(1e-10)))
        rt = model.read_pose(z[:, K:]).cpu()
        rt_err.append((rt[..., o0:o1] - true[..., o0:o1]).norm(dim=-1) * 100)
        # Action-shuffle test: same start, another window's actions
        zs = model.rollout(z[:, :K], a[:, :K - 1], a_shuf[:, K - 1:K - 1 + H])
        e_true.append(((zr - z[:, K:]) ** 2).flatten(2).mean(-1).cpu())
        e_shuf.append(((zs - z[:, K:]) ** 2).flatten(2).mean(-1).cpu())
        if gif_gt is None:
            n = min(4, len(b))
            gif_gt = to_uint8(gt.view(len(b), H, 3, 64, 64)[:n].flatten(0, 1)).reshape(n, H, 64, 64, 3)
            gif_im = to_uint8(rec.view(len(b), H, 3, 64, 64)[:n].flatten(0, 1)).reshape(n, H, 64, 64, 3)
    t_err, yaw_err, p_err, psnr = map(torch.cat, (t_err, yaw_err, p_err, psnr))
    rt_err, e_true, e_shuf = map(torch.cat, (rt_err, e_true, e_shuf))
    h10 = min(10, H)
    hs = [h for h in (1, 5, 10, 25, 50, 100) if h <= H]

    def at(x, h):
        return float(x[:, h - 1].mean())

    obj, agent = ("t_block", "pusher") if pusht else ("cube", "hand")
    res = {
        "task": model.cfg.task,
        "horizons": hs,
        f"{obj}_pos_err_cm": [at(t_err, h) for h in hs],
        f"{obj}_yaw_err_deg": [at(yaw_err, h) for h in hs],
        f"{agent}_pos_err_cm": [at(p_err, h) for h in hs],
        "psnr_db": [at(psnr, h) for h in hs],
        "probe_roundtrip_t_err_cm": float(rt_err.mean()),
        "action_shuffle_ratio_h10": float(e_shuf[:, :h10].mean() / e_true[:, :h10].mean().clamp_min(1e-12)),
        "n_windows": int(len(chosen)),
    }
    try:  # side-by-side GIF: ground truth (top) vs imagination (bottom)
        from PIL import Image
        frames = []
        for t in range(H):
            top = np.concatenate(list(gif_gt[:, t]), axis=1)
            bot = np.concatenate(list(gif_im[:, t]), axis=1)
            frames.append(Image.fromarray(np.concatenate([top, bot], 0)).resize((gif_gt.shape[0] * 128, 256), Image.NEAREST))
        frames[0].save(args.out / "rollouts.gif", save_all=True, append_images=frames[1:], duration=60, loop=0)
    except Exception as exc:
        print("GIF skipped:", exc)
    model.train()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Train and evaluate Modo World Model v0.")
    p.add_argument("--data", type=Path, default=Path("data/pusht_random"))
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--val-episodes", type=int, default=50)
    p.add_argument("--extra-data", type=Path, default=None,
                   help="Optional second source mixed into training (e.g. data/pusht_expert).")
    p.add_argument("--extra-episodes", type=int, default=0)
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
    p.add_argument("--dyn-blocks", type=int, default=4, help="Residual blocks (conv) or layers (transformer).")
    p.add_argument("--dyn-arch", choices=["conv", "transformer"], default="conv",
                   help="Dynamics architecture: FiLM convolutions (default) or a transformer over the latent cells.")
    p.add_argument("--dyn-heads", type=int, default=8, help="Attention heads (transformer only).")
    p.add_argument("--dyn-ckpt-every", type=int, default=0,
                   help="Save the dynamics stage's full state every N steps to OUT/dyn_state.pt and resume from it "
                        "when it exists (0: off, the old behaviour).")
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", choices=sorted(TASKS), default="pusht",
                   help="Which state the probe reads and how large actions are (pick_place for ModoPickPlace-v0).")
    p.add_argument("--velocity-head", action="store_true",
                   help="Also train a head that predicts pusher and block velocities from the latent; the benchmark then "
                        "gives policies those velocities inside imagination (pusht only, off by default).")
    p.add_argument("--velocity-weight", type=float, default=1.0, help="Weight of the velocity loss.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("runs/world_model"))
    p.add_argument("--resume-ae", type=Path, default=None, help="Skip stage 1 and load this checkpoint.")
    p.add_argument("--rebuild-cache", action="store_true", help="Rebuild the frame cache even if its manifest matches.")
    p.add_argument("--eval-only", type=Path, default=None, help="Only evaluate this trained world model.")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)   # modo_sim.seeding: the same PyTorch stream as torch.manual_seed

    t0 = time.perf_counter()
    d = build_cache(args.data, args.episodes, 64, args.out / "cache_64.npz", args.extra_data, args.extra_episodes,
                    rebuild=args.rebuild_cache)
    train_eps, val_eps = split(d, args.val_episodes)
    print(f"Frames {len(d['frames']):,} from {len(d['starts']) - 1} episodes "
          f"({len(train_eps)} train / {len(val_eps)} held-out); cache {(time.perf_counter() - t0) / 60:.1f} min")

    cfg = WorldModelConfig(width=args.width, dyn_width=args.dyn_width, task=args.task,
                           action_dim=TASKS[args.task]["action_dim"], dyn_blocks=args.dyn_blocks,
                           dyn_arch=args.dyn_arch, dyn_heads=args.dyn_heads,
                           **({"velocity_head": True} if args.velocity_head else {}))
    model = ModoWorldModel(cfg).to(args.device)
    print(f"Params: AE {sum(p.numel() for p in [*model.encoder.parameters(), *model.decoder.parameters()]) / 1e6:.2f}M, "
          f"dynamics {sum(p.numel() for p in model.dynamics.parameters()) / 1e6:.2f}M")
    if args.eval_only:
        model = ModoWorldModel.load(args.eval_only, args.device)
        latents = encode_all(model, d, args)
        res = evaluate(model, d, latents, val_eps, args)
        (args.out / "wm_eval.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return
    if args.resume_ae:
        # Load every tensor whose shape matches, so a wider dynamics model (--dyn-width) can reuse
        # a trained autoencoder; with the same widths this loads the whole checkpoint as before.
        own = model.state_dict()
        ckpt = ModoWorldModel.load(args.resume_ae, args.device).state_dict()
        loaded_arch = ModoWorldModel.load(args.resume_ae, "cpu").cfg.dyn_arch
        keep = {k: v for k, v in ckpt.items() if k in own and own[k].shape == v.shape
                and not (k.startswith("dynamics.") and loaded_arch != cfg.dyn_arch)}
        skipped = sorted(set(ckpt) - set(keep))
        if any(not k.startswith("dynamics.") for k in skipped):
            raise ValueError(f"--resume-ae: autoencoder tensors do not match: {skipped[:5]}")
        model.load_state_dict(keep, strict=False)
        if skipped:
            print(f"--resume-ae: kept the autoencoder, re-initialised {len(skipped)} dynamics tensors")
    else:
        train_autoencoder(model, d, train_eps, args)
        model.save(args.out / "wm_ae.pt")
    latents = encode_all(model, d, args)
    train_dynamics(model, d, latents, train_eps, args)
    model.save(args.out / "wm.pt", args={k: str(v) for k, v in vars(args).items()})
    (args.out / "dyn_state.pt").unlink(missing_ok=True)   # the finished model replaces the resume state

    res = evaluate(model, d, latents, val_eps, args)
    res["minutes"] = (time.perf_counter() - t0) / 60
    (args.out / "wm_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
