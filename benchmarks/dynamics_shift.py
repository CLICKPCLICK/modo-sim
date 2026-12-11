"""Does a world model notice when the physics changes?

A world model trained in one world is used where the world differs: a slippery or sticky
table, a heavier block, different lighting. Khan and Siljak (2026) report, for frozen-feature
world models on Push-T, that ensemble disagreement falls when the floor becomes slippery
(error doubles) and rises under a lighting change that leaves physics untouched. Modo can
test this exactly, because the shifted physics is a MuJoCo parameter and the true error is
known.

For each variant this script edits the MuJoCo scene, records random-interaction episodes
(the same policy the world models were trained on, on held-out seeds, so only the world
changes), rolls the ensemble out open-loop on them and reports the true T-block error next
to two signals that need no ground truth: ensemble disagreement and round-trip probe error.

    python benchmarks/dynamics_shift.py --models runs/wm_cpu/wm.pt runs/wm_rand_s1/wm.pt runs/wm_rand_s2/wm.pt \
        --episodes 30 --out results/dynamics_shift_cpu.json

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_hallucination import auroc, encode, signals_for_set, spearman  # noqa: E402

from modo_sim.data import collect_episode  # noqa: E402
from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH  # noqa: E402
from modo_sim.neural.world_model import ModoWorldModel, preprocess_frames  # noqa: E402

T_JOINTS = ("t_x", "t_y", "t_yaw")


def _scale_attr(xml: str, names, attr: str, k: float, tag: str = "joint") -> str:
    def repl(m: re.Match) -> str:
        el = m.group(0)
        if not any(f'name="{n}"' in el for n in names):
            return el
        return re.sub(rf'{attr}="([\d.eE+-]+)"', lambda v: f'{attr}="{float(v.group(1)) * k:.6g}"', el)
    return re.sub(rf"<{tag}\b[^>]*/>", repl, xml)


def variant_xml(base: str, name: str) -> str:
    """The Push-T scene with one change. Physics variants keep every pixel the same at rest."""
    if name == "nominal":
        return base
    if name in ("slippery", "sticky"):
        k = 0.3 if name == "slippery" else 3.0
        x = _scale_attr(base, T_JOINTS, "frictionloss", k)
        return _scale_attr(x, T_JOINTS, "damping", k)
    if name == "heavy":
        return _scale_attr(base, ("t_block_bar", "t_block_stem"), "density", 3.0, tag="geom")
    if name == "dim_light":
        return re.sub(r'(<light name="overhead_key"[^>]*diffuse=")([^"]+)"', r'\g<1>0.30 0.30 0.30"', base)
    raise ValueError(name)


def _collect(job):
    seed, xml_path, steps = job
    ep, _ = collect_episode(seed, "random", steps, None, {"xml_path": xml_path})
    return ep


class _NoInverse:
    def __call__(self, prev, nxt):
        return torch.zeros(len(prev), 2)


def score_set(sig: dict, threshold_cm: float, horizons) -> dict:
    true = sig["true"]
    out = {"true_t_err_cm_at": {str(h): float(true[:, h - 1].mean()) for h in horizons}}
    for name in ("ensemble", "roundtrip"):
        s = sig[name]
        out[name] = {
            "mean_at": {str(h): float(s[:, h - 1].mean()) for h in horizons},
            "spearman_pooled": spearman(s.ravel(), true.ravel()),
            f"auroc_err_gt_{threshold_cm:g}cm": auroc(s.ravel(), true.ravel() > threshold_cm),
        }
    out["_pooled"] = {k: sig[k].ravel() for k in ("true", "ensemble", "roundtrip")}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", type=Path, required=True)
    p.add_argument("--variants", nargs="+", default=["nominal", "slippery", "sticky", "heavy", "dim_light"])
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--first-seed", type=int, default=900_000)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--windows", type=int, default=256)
    p.add_argument("--threshold-cm", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    t0 = time.perf_counter()
    models = [ModoWorldModel.load(m) for m in a.models]
    base = DEFAULT_SCENE_PATH.read_text()
    tmp = Path(tempfile.mkdtemp(prefix="modo_shift_"))
    hs = [h for h in (5, 10, 25, 50) if h <= a.horizon]
    res = {"models": [str(m) for m in a.models], "episodes": a.episodes, "horizon": a.horizon, "variants": {}}
    pooled = {}
    for v in a.variants:
        xml_path = DEFAULT_SCENE_PATH.parent / f".shift_{v}.xml"
        xml_path.write_text(variant_xml(base, v))
        try:
            jobs = [(a.first_seed + i, str(xml_path), a.steps) for i in range(a.episodes)]
            with mp.get_context("spawn").Pool(a.workers) as pool:
                eps = pool.map(_collect, jobs)
        finally:
            xml_path.unlink(missing_ok=True)
        torch.set_grad_enabled(False)
        fr = np.concatenate([preprocess_frames(e["rgb"], models[0].cfg.image_size) for e in eps])
        st = torch.from_numpy(np.concatenate([e["state"].astype(np.float32) for e in eps]))
        ac = torch.from_numpy(np.concatenate([np.concatenate([e["action"], np.zeros((1, 2))]).astype(np.float32)
                                              for e in eps]))
        starts = np.cumsum([0] + [len(e["state"]) for e in eps])
        z = encode(models[0], fr)
        sig = signals_for_set(models, _NoInverse(), z, st, ac, starts, list(range(len(eps))),
                              a.horizon, a.windows, 0)
        r = score_set(sig, a.threshold_cm, hs)
        pooled[v] = r.pop("_pooled")
        r["block_moved_cm_per_step"] = float(np.mean([np.linalg.norm(np.diff(e["state"][:, 4:6], axis=0), axis=1).mean()
                                                      for e in eps]) * 100)
        res["variants"][v] = r
        print(f"{v:<10} true@50 {r['true_t_err_cm_at']['50']:.2f} cm  ensemble@50 {r['ensemble']['mean_at']['50']:.2f}  "
              f"roundtrip@50 {r['roundtrip']['mean_at']['50']:.2f}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    if "nominal" in pooled:
        # Shift detection: can the signal tell shifted-world steps from nominal-world steps?
        res["shift_detection_auroc"] = {
            v: {s: auroc(np.concatenate([pooled[v][s], pooled["nominal"][s]]),
                         np.concatenate([np.ones(len(pooled[v][s]), bool), np.zeros(len(pooled["nominal"][s]), bool)]))
                for s in ("ensemble", "roundtrip", "true")}
            for v in pooled if v != "nominal"}
    res["minutes"] = (time.perf_counter() - t0) / 60
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res.get("shift_detection_auroc", {}), indent=2))


if __name__ == "__main__":
    main()
