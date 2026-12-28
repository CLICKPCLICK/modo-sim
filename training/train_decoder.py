# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Train a diffusion decoder for a trained Modo World Model v0 and compare it with v0's decoder.

The world model (encoder, probe, dynamics) stays frozen; only the decoder is trained.
Evaluation imagines held-out episodes open-loop and decodes the same imagined latents
with both decoders, reporting PSNR (higher = closer to the true frame) and a sharpness
ratio (mean image-gradient energy of the decoded frame divided by that of the true
frame: 1.0 = as sharp as reality, well below 1 = blurred).

    python training/train_decoder.py --world-model runs/world_model/wm.pt \
        --cache runs/world_model/cache_64.npz --steps 60000 --device cuda
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from modo_sim.neural.diffusion_decoder import DiffusionDecoder, DiffusionDecoderConfig
from modo_sim.neural.world_model import ModoWorldModel, to_tensor, to_uint8
from modo_sim.seeding import seed_everything


def episode_split(starts: np.ndarray, n_val: int):
    n = len(starts) - 1
    return list(range(n - n_val)), list(range(n - n_val, n))


def frame_ids(starts, eps):
    return np.concatenate([np.arange(starts[e], starts[e + 1]) for e in eps])


def window_starts(starts, eps, length):
    return np.concatenate([np.arange(starts[e], starts[e + 1] - length + 1) for e in eps])


@torch.no_grad()
def encode(wm, frames: np.ndarray, device, bs=512) -> torch.Tensor:
    out = []
    for i in range(0, len(frames), bs):
        out.append(wm.encoder(to_tensor(frames[i:i + bs]).to(device)).cpu())
    return torch.cat(out)


def sharpness(x: torch.Tensor) -> torch.Tensor:
    """Mean absolute spatial gradient per image, x: (N, 3, H, W) in [-1, 1]."""
    gx = (x[..., :, 1:] - x[..., :, :-1]).abs().flatten(1).mean(1)
    gy = (x[..., 1:, :] - x[..., :-1, :]).abs().flatten(1).mean(1)
    return gx + gy


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    mse = ((a - b) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(4.0 / mse.clamp_min(1e-10))


@torch.no_grad()
def evaluate(wm, dec, d, latents, val_eps, args) -> dict:
    dev, K, H = args.device, wm.cfg.context, args.horizon
    rng = np.random.default_rng(123)
    ws = window_starts(d["starts"], val_eps, K + H)
    chosen = torch.from_numpy(rng.choice(ws, min(args.eval_windows, len(ws)), replace=False))
    frames, actions = d["frames"], torch.from_numpy(d["actions"])
    hs = [h for h in (0, 1, 10, 25, 50, 100) if h <= H]
    acc = {k: {h: [] for h in hs} for k in ("psnr_v0", "psnr_diff", "sharp_v0", "sharp_diff")}
    gif = None
    for i in range(0, len(chosen), 16):
        b = chosen[i:i + 16]
        idx = b[:, None] + torch.arange(K + H)[None]
        z = latents[idx].to(dev)
        a = actions[idx].to(dev)
        zr = wm.rollout(z[:, :K], a[:, :K - 1], a[:, K - 1:K - 1 + H])            # (B, H, C, 8, 8)
        zr = torch.cat([z[:, K - 1:K], zr], 1)                                     # h = 0 is the real latent
        gt = to_tensor(frames[idx[:, K - 1:K + H].numpy()].reshape(-1, 64, 64, 3)).to(dev).view(len(b), H + 1, 3, 64, 64)
        for h in hs:
            v0 = wm.decoder(zr[:, h])
            df = dec.sample(zr[:, h], steps=args.ddim_steps, seed=h)
            true = gt[:, h]
            sh = sharpness(true).clamp_min(1e-6)
            acc["psnr_v0"][h].append(psnr(v0, true).cpu())
            acc["psnr_diff"][h].append(psnr(df, true).cpu())
            acc["sharp_v0"][h].append((sharpness(v0) / sh).cpu())
            acc["sharp_diff"][h].append((sharpness(df) / sh).cpu())
        if gif is None:  # rows: truth, v0 decoder, diffusion decoder; 4 episodes side by side
            n = min(4, len(b))
            t_ids = list(range(0, H + 1, 2))
            v0_all = wm.decoder(zr[:n, t_ids].flatten(0, 1)).view(n, len(t_ids), 3, 64, 64)
            df_all = dec.sample(zr[:n, t_ids].flatten(0, 1), steps=args.ddim_steps).view(n, len(t_ids), 3, 64, 64)
            gif = [to_uint8(x[:, :].flatten(0, 1).cpu()).reshape(n, len(t_ids), 64, 64, 3)
                   for x in (gt[:n, t_ids], v0_all, df_all)]
    res = {"horizons": hs, "n_windows": int(len(chosen)), "ddim_steps": args.ddim_steps}
    for k, v in acc.items():
        res[k] = [float(torch.cat(v[h]).mean()) for h in hs]
    try:
        from PIL import Image
        imgs = []
        for t in range(gif[0].shape[1]):
            rows = [np.concatenate(list(g[:, t]), axis=1) for g in gif]
            imgs.append(Image.fromarray(np.concatenate(rows, 0)).resize((gif[0].shape[0] * 128, 384), Image.NEAREST))
        imgs[0].save(args.out / "decoder_compare.gif", save_all=True, append_images=imgs[1:], duration=80, loop=0)
    except Exception as exc:  # pragma: no cover
        print("GIF skipped:", exc)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--world-model", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="cache_64.npz written by train_world_model.py")
    p.add_argument("--val-episodes", type=int, default=20)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--widths", type=int, nargs="+", default=[64, 128, 128])
    p.add_argument("--ddim-steps", type=int, default=10)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--eval-windows", type=int, default=64)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--ckpt-every", type=int, default=10000)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("runs/decoder"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)   # modo_sim.seeding: the same PyTorch stream as torch.manual_seed

    wm = ModoWorldModel.load(args.world_model, args.device)
    d = dict(np.load(args.cache))
    train_eps, val_eps = episode_split(d["starts"], args.val_episodes)
    t0 = time.perf_counter()
    latents = encode(wm, d["frames"], args.device)
    print(f"Encoded {len(latents):,} frames in {time.perf_counter() - t0:.0f}s", flush=True)

    ck_path = args.out / "decoder.pt"
    if args.eval_only:
        ema = DiffusionDecoder.load(ck_path, args.device)
    else:
        dec = DiffusionDecoder(DiffusionDecoderConfig(widths=tuple(args.widths))).to(args.device)
        ema = copy.deepcopy(dec).eval().requires_grad_(False)
        print(f"Decoder params: {sum(p.numel() for p in dec.parameters()) / 1e6:.2f}M", flush=True)
        opt = torch.optim.AdamW(dec.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.02)
        ids = torch.from_numpy(frame_ids(d["starts"], train_eps))
        frames = torch.from_numpy(d["frames"])
        t0 = time.perf_counter()
        for step in range(1, args.steps + 1):
            b = ids[torch.randint(0, len(ids), (args.batch,))]
            x0 = to_tensor(frames[b]).to(args.device)
            loss = dec.loss(x0, latents[b].to(args.device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pd in zip(ema.parameters(), dec.parameters()):
                    pe.lerp_(pd, 1 - 0.999)
            if step % args.log_every == 0 or step == args.steps:
                print(f"  [DEC] step {step}/{args.steps} loss {loss.item():.4f} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
            if step % args.ckpt_every == 0 or step == args.steps:
                ema.save(ck_path, step=step, world_model=str(args.world_model))
    res = evaluate(wm, ema, d, latents, val_eps, args)
    res["world_model"] = str(args.world_model)
    (args.out / "decoder_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
