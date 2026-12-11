"""Learn 3D Gaussian splats from 2D images (the 3DGS training step), on CPU.

This is the "2D to 3D" half of Phase 1.5: instead of building Gaussians from the MuJoCo
geometry (``procedural_scene``), we photograph each object from many viewpoints and fit
Gaussians to the photos with a differentiable rasterizer, as 3D Gaussian Splatting does for
real captures. The photos here are MuJoCo renders with known cameras and segmentation masks;
the same code runs on real photos once camera poses (e.g. from COLMAP) and masks (e.g. from
a segmentation model) are available.

Workflow (see ``scripts/fit_gs_scene.py``):

1. ``capture_views``: render one object (the static scene, the T-block or the pusher) from a
   ring of cameras, with every other movable object hidden, plus its segmentation mask.
2. ``fit_gaussians``: optimise means, scales, rotations, colours and opacities so the rendered
   images match the photos (L1 + mask loss), starting from random points in a box.
3. ``to_body_frame`` + ``compose_scene``: express each object's Gaussians in its body frame and
   join them into a ``GaussianScene``, which ``GaussianSplatRenderer`` moves with the poses.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from .gs_renderer import GaussianScene, quat_to_rotmat


# ------------------------------------------------------------------------------- cameras
@dataclass
class View:
    image: torch.Tensor   # (H, W, 3) float in [0, 1]
    mask: torch.Tensor    # (H, W) float, 1 on the object
    W: np.ndarray         # (3, 3) world -> camera rotation (camera looks down -z)
    pos: np.ndarray       # (3,) camera position
    f: float              # focal length in pixels


def _gl_camera(renderer: mujoco.Renderer) -> tuple[np.ndarray, np.ndarray, float]:
    """World->camera rotation, position and vertical field of view of the last rendered view."""
    cams = renderer.scene.camera
    pos = np.mean([np.array(c.pos) for c in cams[:2]], 0)
    fwd = np.array(cams[0].forward, float)
    up = np.array(cams[0].up, float)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    W = np.stack([right, up, -fwd])
    c = cams[0]
    fovy = 2 * math.atan((c.frustum_top - c.frustum_bottom) / 2 / c.frustum_near)
    return W, pos, fovy


def capture_views(model: mujoco.MjModel, data: mujoco.MjData, body_names: list[str], hide_bodies: list[str],
                  lookat, distance: float, n_azimuth: int = 12, elevations=(-80, -55, -35), size: int = 96,
                  background=(1.0, 1.0, 1.0)) -> list[View]:
    """Render the given bodies from a ring of free cameras; other listed bodies are hidden.

    Pixels outside the object mask are replaced by ``background`` (as a matted capture).
    """
    m = model
    hide_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in hide_bodies}
    keep_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in body_names}
    old_group = m.geom_group.copy()
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in hide_ids:
            m.geom_group[g] = 5
    opt = mujoco.MjvOption()
    opt.geomgroup[5] = 0
    views = []
    try:
        mujoco.mj_forward(m, data)
        r = mujoco.Renderer(m, size, size)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = distance
        bg = torch.tensor(background, dtype=torch.float32)
        for j, el in enumerate(elevations):
            for k in range(n_azimuth):
                cam.azimuth = 360.0 * (k + 0.5 * (j % 2)) / n_azimuth  # stagger alternate rings
                cam.elevation = el
                r.update_scene(data, camera=cam, scene_option=opt)
                rgb = r.render().copy()
                W, pos, fovy = _gl_camera(r)
                r.enable_segmentation_rendering()
                r.update_scene(data, camera=cam, scene_option=opt)
                seg = r.render()[..., 0]
                r.disable_segmentation_rendering()
                geom_body = np.where(seg >= 0, m.geom_bodyid[np.clip(seg, 0, None)], -1)
                mask = np.isin(geom_body, list(keep_ids)) & (seg >= 0)
                img = torch.from_numpy(rgb).float() / 255
                mk = torch.from_numpy(mask).float()
                img = img * mk[..., None] + bg * (1 - mk[..., None])
                f = 0.5 * size / math.tan(fovy / 2)
                views.append(View(img, mk, W, pos, f))
        r.close()
    finally:
        m.geom_group[:] = old_group
    return views


# --------------------------------------------------------------------------- rasterizer
def _quat_to_rotmat_t(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def rasterize(means, scales, quats, colors, opac, W, cam_pos, f, size: int, background, tile: int = 16):
    """Differentiable front-to-back splatting. Returns (H, W, 3) image and (H, W) accumulated alpha."""
    Wt = torch.as_tensor(W, dtype=torch.float32)
    pc = (means - torch.as_tensor(cam_pos, dtype=torch.float32)) @ Wt.T
    depth = -pc[:, 2]
    keep = depth > 1e-3
    pc, depth = pc[keep], depth[keep]
    R = _quat_to_rotmat_t(quats[keep])
    M = R * scales[keep][:, None, :]
    cov = Wt @ (M @ M.transpose(1, 2)) @ Wt.T
    J = torch.zeros(len(pc), 2, 3)
    J[:, 0, 0] = f / depth
    J[:, 0, 2] = f * pc[:, 0] / depth ** 2
    J[:, 1, 1] = -f / depth
    J[:, 1, 2] = -f * pc[:, 1] / depth ** 2
    cov2 = J @ cov @ J.transpose(1, 2) + 0.3 * torch.eye(2)
    a, b, c = cov2[:, 0, 0], cov2[:, 0, 1], cov2[:, 1, 1]
    det = a * c - b * b
    conic = torch.stack([c / det, -b / det, a / det], -1)
    u = size / 2 + f * pc[:, 0] / depth
    v = size / 2 - f * pc[:, 1] / depth
    col, op = colors[keep], opac[keep]
    with torch.no_grad():
        lam = 0.5 * (a + c) + torch.sqrt(torch.clamp(0.25 * (a - c) ** 2 + b * b, min=0))
        rad = torch.ceil(3 * torch.sqrt(lam))
        order = torch.argsort(depth)
    u, v, conic, op, col, rad = u[order], v[order], conic[order], op[order], col[order], rad[order]
    bg = torch.as_tensor(background, dtype=torch.float32)
    rows, alphas = [], []
    for y0 in range(0, size, tile):
        row, arow = [], []
        for x0 in range(0, size, tile):
            y1, x1 = min(y0 + tile, size), min(x0 + tile, size)
            with torch.no_grad():
                hit = (u + rad >= x0) & (u - rad <= x1) & (v + rad >= y0) & (v - rad <= y1)
                idx = torch.nonzero(hit).squeeze(1)
            n_pix = (y1 - y0) * (x1 - x0)
            if len(idx) == 0:
                row.append(bg.expand(y1 - y0, x1 - x0, 3))
                arow.append(torch.zeros(y1 - y0, x1 - x0))
                continue
            ys, xs = torch.meshgrid(torch.arange(y0, y1, dtype=torch.float32) + 0.5,
                                    torch.arange(x0, x1, dtype=torch.float32) + 0.5, indexing="ij")
            dx = xs.reshape(-1, 1) - u[idx][None]
            dy = ys.reshape(-1, 1) - v[idx][None]
            cn = conic[idx]
            power = -0.5 * (cn[:, 0] * dx * dx + 2 * cn[:, 1] * dx * dy + cn[:, 2] * dy * dy)
            alpha = (op[idx] * torch.exp(power.clamp(max=0))).clamp(max=0.99)
            trans = torch.cumprod(torch.cat([torch.ones(n_pix, 1), 1 - alpha[:, :-1]], 1), 1)
            w = trans * alpha
            acc = w.sum(1, keepdim=True)
            pix = w @ col[idx] + (1 - acc) * bg
            row.append(pix.reshape(y1 - y0, x1 - x0, 3))
            arow.append(acc.reshape(y1 - y0, x1 - x0))
        rows.append(torch.cat(row, 1))
        alphas.append(torch.cat(arow, 1))
    return torch.cat(rows, 0), torch.cat(alphas, 0)


# ------------------------------------------------------------------------------- fitting
@dataclass
class FittedGaussians:
    means: np.ndarray
    scales: np.ndarray
    quats: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray


def fit_gaussians(views: list[View], box_lo, box_hi, n: int = 3000, iters: int = 1500, lr: float = 0.01,
                  background=(1.0, 1.0, 1.0), seed: int = 0, prune_every: int = 300, log_every: int = 250,
                  log=print) -> tuple[FittedGaussians, dict]:
    """Fit ``n`` Gaussians to the views, starting from random points in the box [lo, hi]."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = torch.tensor(box_lo, dtype=torch.float32), torch.tensor(box_hi, dtype=torch.float32)
    span = float((hi - lo).max())
    means = (lo + (hi - lo) * torch.rand(n, 3, generator=g)).requires_grad_()
    log_s = torch.full((n, 3), math.log(span / 60)).requires_grad_()
    quats = torch.cat([torch.ones(n, 1), torch.zeros(n, 3)], 1).requires_grad_()
    col_l = torch.zeros(n, 3).requires_grad_()
    op_l = torch.full((n,), -1.0).requires_grad_()
    params = [means, log_s, quats, col_l, op_l]
    opt = torch.optim.Adam([
        {"params": [means], "lr": lr * span * 0.1},
        {"params": [log_s], "lr": lr * 0.5},
        {"params": [quats], "lr": lr * 0.1},
        {"params": [col_l], "lr": lr * 2.5},
        {"params": [op_l], "lr": lr * 5},
    ])
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    hist = []
    size = views[0].image.shape[0]
    for it in range(1, iters + 1):
        vw = views[rng.integers(len(views))]
        img, acc = rasterize(means, log_s.exp(), quats, torch.sigmoid(col_l), torch.sigmoid(op_l),
                             vw.W, vw.pos, vw.f, size, background)
        loss = (img - vw.image).abs().mean() + 0.1 * F.binary_cross_entropy(acc.clamp(1e-4, 1 - 1e-4), vw.mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            log_s.clamp_(math.log(span / 2000), math.log(span / 8))
            means.data = torch.max(torch.min(means, hi + 0.1 * span), lo - 0.1 * span)
        hist.append(float(loss.detach()))
        if prune_every and it % prune_every == 0 and it < iters * 0.8:
            with torch.no_grad():
                # Relocate nearly transparent Gaussians onto copies of the most opaque ones (densify).
                o = torch.sigmoid(op_l)
                dead = torch.nonzero(o < 0.02).squeeze(1)
                if len(dead):
                    src = torch.multinomial(o, len(dead), replacement=True, generator=g)
                    means.data[dead] = means.data[src] + torch.randn(len(dead), 3, generator=g) * log_s.exp()[src]
                    log_s.data[dead] = log_s.data[src] - math.log(1.6)
                    quats.data[dead] = quats.data[src]
                    col_l.data[dead] = col_l.data[src]
                    op_l.data[dead] = -1.0
                    for p in params:  # reset Adam state of moved Gaussians
                        st = opt.state.get(p, {})
                        for key in ("exp_avg", "exp_avg_sq"):
                            if key in st:
                                st[key][dead] = 0
        if log_every and it % log_every == 0:
            log(f"  iter {it:5d}  loss {np.mean(hist[-log_every:]):.4f}  ({time.perf_counter() - t0:.0f} s)")
    with torch.no_grad():
        o = torch.sigmoid(op_l)
        keep = o > 0.02
        fg = FittedGaussians(means[keep].numpy().astype(np.float64), log_s.exp()[keep].numpy().astype(np.float64),
                             F.normalize(quats[keep], dim=-1).numpy().astype(np.float64),
                             torch.sigmoid(col_l)[keep].numpy().astype(np.float64), o[keep].numpy().astype(np.float64))
    return fg, {"final_loss": float(np.mean(hist[-100:])), "n_kept": int(keep.sum()), "seconds": time.perf_counter() - t0}


@torch.no_grad()
def view_psnr(fg: FittedGaussians, views: list[View], background=(1.0, 1.0, 1.0)) -> float:
    vals = []
    for vw in views:
        img, _ = rasterize(torch.tensor(fg.means, dtype=torch.float32), torch.tensor(fg.scales, dtype=torch.float32),
                           torch.tensor(fg.quats, dtype=torch.float32), torch.tensor(fg.colors, dtype=torch.float32),
                           torch.tensor(fg.opacities, dtype=torch.float32), vw.W, vw.pos, vw.f, vw.image.shape[0],
                           background)
        mse = float(((img - vw.image) ** 2).mean())
        vals.append(10 * math.log10(1 / max(mse, 1e-10)))
    return float(np.mean(vals))


# ----------------------------------------------------------------------------- composing
def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def to_body_frame(fg: FittedGaussians, body_pos, body_quat) -> FittedGaussians:
    """Express world-frame Gaussians fitted with the body at (pos, quat) in that body's frame."""
    R = quat_to_rotmat(np.asarray(body_quat, float))
    q_inv = np.asarray(body_quat, float) * np.array([1, -1, -1, -1])
    return FittedGaussians((fg.means - np.asarray(body_pos, float)) @ R, fg.scales,
                           _quat_mul(np.broadcast_to(q_inv, fg.quats.shape), fg.quats), fg.colors, fg.opacities)


def compose_scene(parts: dict[str, FittedGaussians], static_poses: dict, background) -> GaussianScene:
    """Join per-body Gaussians (each in its body frame) into one GaussianScene."""
    names = list(parts)
    cat = lambda k: np.concatenate([getattr(parts[n], k) for n in names])  # noqa: E731
    body = np.concatenate([np.full(len(parts[n].means), i) for i, n in enumerate(names)])
    return GaussianScene(cat("means"), cat("scales"), cat("quats"), cat("colors"), cat("opacities"), body, names,
                         static_poses, np.asarray(background, float))
