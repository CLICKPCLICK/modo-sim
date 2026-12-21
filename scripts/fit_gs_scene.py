"""Learn a Modo task's 3D Gaussian Splatting scene from multi-view 2D images.

Each object (the static table scene, the T-block, the pusher) is photographed from a ring of
cameras with the others hidden, fitted with Gaussians from random points (no geometry is
read from the simulator), moved into its body frame and composed into one scene:

    python scripts/fit_gs_scene.py --out research/scenes/push_t_fitted.ply --eval research/results/render/gs_fitted_eval.json

The .ply loads with ``gym.make("ModoPushT-v0", render_backend="3dgs",
renderer_kwargs={"scene_path": "research/scenes/push_t_fitted.ply"})``. With ``--eval`` the script
compares it with MuJoCo's own camera over scripted-expert episodes (PSNR, T-block mask IoU)
and with the procedural scene, and reports PSNR on held-out views of each object.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

import modo_sim  # noqa: F401  (registers the environments)
from modo_sim.env import scene_path
from modo_sim.experts import PushTExpert
from modo_sim.physics.mujoco_backend import MujocoBackend
from modo_sim.render.gs_fit import capture_views, compose_scene, fit_gaussians, to_body_frame, view_psnr
from modo_sim.render.gs_renderer import procedural_scene, write_ply

WHITE = (1.0, 1.0, 1.0)


def _t_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return (b > 150) & (r < 120) & (b - g > 40)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2) / 255 ** 2
    return 10 * math.log10(1 / max(mse, 1e-10))


def evaluate(env_id: str, scene_file: Path, seeds, steps: int) -> dict:
    out = {}
    for name, kw in [("fitted", {"scene_path": str(scene_file)}), ("procedural", {})]:
        rows = []
        for seed in seeds:
            em = gym.make(env_id, obs_mode="rgb_state")
            eg = gym.make(env_id, obs_mode="rgb_state", render_backend="3dgs", renderer_kwargs=kw)
            om, _ = em.reset(seed=seed)
            og, _ = eg.reset(seed=seed)
            ex = PushTExpert(em.unwrapped.backend)
            ps, ious = [], []
            for _ in range(steps):
                a = ex(om)
                om, _, tm, tr, _ = em.step(a)
                og, *_ = eg.step(a)
                ps.append(_psnr(om["rgb"], og["rgb"]))
                m1, m2 = _t_mask(om["rgb"]), _t_mask(og["rgb"])
                ious.append((m1 & m2).sum() / max((m1 | m2).sum(), 1))
                if tm or tr:
                    break
            em.close()
            eg.close()
            rows.append({"seed": seed, "steps": len(ps), "psnr_db": float(np.mean(ps)), "t_mask_iou": float(np.mean(ious)),
                         "t_mask_iou_first20": float(np.mean(ious[:20])), "t_mask_iou_last20": float(np.mean(ious[-20:]))})
        out[name] = {"episodes": rows, "psnr_db": float(np.mean([r["psnr_db"] for r in rows])),
                     "t_mask_iou": float(np.mean([r["t_mask_iou"] for r in rows]))}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--size", type=int, default=96, help="capture resolution")
    p.add_argument("--iters", type=float, default=1.0, help="multiplier on the default iteration counts")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--eval", type=Path, default=None, help="write the evaluation JSON here")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--eval-steps", type=int, default=300)
    a = p.parse_args()
    t0 = time.perf_counter()
    backend = MujocoBackend(xml_path=scene_path(a.env_id))
    backend.reset(seed=0)
    m, d = backend.model, backend.data
    mujoco.mj_forward(m, d)
    bid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(m.nbody)}
    movable = ["t_block", "pusher"] if "t_block" in bid else [n for n in bid if n not in ("world", "target_t")]
    static_bodies = [n for n in bid if n not in movable]
    # object -> (bodies shown, look-at, camera distance, fit box half-size or explicit box, n, iterations)
    jobs = {"static": (static_bodies, np.zeros(3), 1.25, (np.array([-0.47, -0.47, -0.012]), np.array([0.47, 0.47, 0.06])),
                       6000, int(2400 * a.iters))}
    for name in movable:
        c = d.xpos[bid[name]].copy()
        half = 0.11 if name != "pusher" else 0.04
        jobs[name] = ([name], c, 0.45 if name != "pusher" else 0.22, (c - half, c + half),
                      2000 if name != "pusher" else 600, int(900 * a.iters))
    parts, report = {}, {"env_id": a.env_id, "capture_size": a.size, "objects": {}}
    for obj, (bodies, look, dist, (lo, hi), n, iters) in jobs.items():
        hide = [b for b in movable if b not in bodies]
        views = capture_views(m, d, bodies, hide, look, dist, size=a.size, background=WHITE)
        held = capture_views(m, d, bodies, hide, look, dist, n_azimuth=6, elevations=(-65, -45), size=a.size,
                             background=WHITE)
        print(f"{obj}: {len(views)} training views, fitting {n} Gaussians for {iters} iterations", flush=True)
        fg, info = fit_gaussians(views, lo, hi, n=n, iters=iters, background=WHITE)
        info["psnr_train_views"] = view_psnr(fg, views, WHITE)
        info["psnr_heldout_views"] = view_psnr(fg, held, WHITE)
        print(f"  {obj}: kept {info['n_kept']}, PSNR train {info['psnr_train_views']:.1f} dB, "
              f"held-out {info['psnr_heldout_views']:.1f} dB", flush=True)
        report["objects"][obj] = info
        if obj == "static":
            parts["world"] = fg
        else:
            parts[obj] = to_body_frame(fg, d.xpos[bid[obj]], d.xquat[bid[obj]])
    ref = procedural_scene(backend)
    static_poses = {n: (d.xpos[bid[n]].copy(), d.xquat[bid[n]].copy()) for n in parts}
    scene = compose_scene(parts, static_poses, ref.background)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_ply(scene, a.out)
    report["n_gaussians"] = len(scene)
    report["fit_minutes"] = (time.perf_counter() - t0) / 60
    print(f"wrote {a.out}: {len(scene)} Gaussians ({report['fit_minutes']:.1f} min)", flush=True)
    if a.eval is not None:
        report["vs_mujoco_camera"] = evaluate(a.env_id, a.out, a.eval_seeds, a.eval_steps)
        for k, v in report["vs_mujoco_camera"].items():
            print(f"  {k:<10} PSNR {v['psnr_db']:.1f} dB  T-block mask IoU {v['t_mask_iou']:.3f}")
        a.eval.parent.mkdir(parents=True, exist_ok=True)
        a.eval.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
