# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Track a hand-pushed T block and the pusher in phone videos taken from above.

No markers are used. The block is found by colour (red), and the pusher (a wooden stick or a finger) by
its lighter tan colour. A T-shaped template (bar and stem, sizes in pixels) is fitted to the red mask in
every frame by maximising the overlap; the pusher tip is the point of the pusher mask nearest the block.

    python scripts/real2sim/home/track.py --frames-dir runs/home_pusht --fit-template
    python scripts/real2sim/home/track.py --frames-dir runs/home_pusht

Input: clipNN.npy (frames at 10 Hz, BGR) from decode.py. Output per clip: clipNN_track.npz with
t (x, y, yaw in pixels and radians), iou, inside (fraction of the template inside the image),
tip (x, y in pixels, NaN when no pusher), tip_dist (pixels from the tip to the block outline).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

DS = 2  # fit on frames downscaled by this factor


def masks(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = h[..., 0], h[..., 1], h[..., 2]
    red = ((((hue < 10) | (hue > 165)) & (sat > 90) & (val > 40))
           # glare turns parts of the box pink: lower saturation, but only in the narrow red band (not skin)
           | (((hue < 4) | (hue > 160)) & (sat > 45) & (val > 100))).astype(np.uint8)
    tan = ((h[..., 0] >= 8) & (h[..., 0] <= 28) & (h[..., 1] > 50) & (h[..., 1] < 200) & (h[..., 2] > 70)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(red)
    block = np.zeros_like(red)
    H, W = red.shape
    # the table edge at the image border is reddish too: skip tall strips that touch the left or right border
    valid = [k for k in range(1, n) if st[k, 4] > 800
             and not (st[k, 3] > 0.7 * H and (st[k, 0] == 0 or st[k, 0] + st[k, 2] >= W))]
    if valid:
        k0 = max(valid, key=lambda j: st[j, 4])
        if st[k0, 4] > 3000:
            block = (lab == k0).astype(np.uint8)
            # text and glare can split the box into pieces: add nearby red pieces
            near = cv2.dilate(block, np.ones((31, 31), np.uint8))
            for k in valid:
                if k != k0 and np.any(near[lab == k]):
                    block[lab == k] = 1
            block = cv2.morphologyEx(block, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    tan[block > 0] = 0
    return block, tan


def t_polys(pose, dims):
    """Corners of the bar and the stem of a T at pose (x, y, yaw) in pixels. Origin: centre of the bar;
    the stem points along -y of the block frame (as in Modo)."""
    Lb, Wb, Ls, Ws = dims
    bar = np.array([[-Lb / 2, -Wb / 2], [Lb / 2, -Wb / 2], [Lb / 2, Wb / 2], [-Lb / 2, Wb / 2]])
    stem = np.array([[-Ws / 2, -Wb / 2 - Ls], [Ws / 2, -Wb / 2 - Ls], [Ws / 2, -Wb / 2], [-Ws / 2, -Wb / 2]])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    R = np.array([[c, -s], [s, c]])
    return [(p @ R.T + pose[:2]) for p in (bar, stem)]


def render(pose, dims, shape):
    m = np.zeros(shape, np.uint8)
    for p in t_polys(pose, dims):
        cv2.fillPoly(m, [np.round(p * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
    return m


def iou(pose, dims, mask):
    r = render(pose, dims, mask.shape)
    inter = np.logical_and(r, mask).sum()
    return inter / max(1, np.logical_or(r, mask).sum())


def fit_pose(mask, dims, init=None):
    """Best T pose for a (downscaled) block mask: coarse search over yaw, then Nelder-Mead."""
    ys, xs = np.nonzero(mask)
    if xs.size < 200:
        return None, 0.0
    cx, cy = xs.mean(), ys.mean()
    cands = []
    if init is not None:
        cands.append(np.asarray(init, float))
    for yaw in np.deg2rad(np.arange(0, 360, 10)):
        # the template origin (bar centre) is not the mask centroid: shift along the stem axis
        off = (dims[3] * dims[2] * (dims[1] / 2 + dims[2] / 2)) / (dims[0] * dims[1] + dims[2] * dims[3])
        cands.append(np.array([cx - off * np.sin(yaw), cy + off * np.cos(yaw), yaw]))
    best = max(cands, key=lambda p: iou(p, dims, mask))
    simplex = np.array([best, best + [3, 0, 0], best + [0, 3, 0], best + [0, 0, 0.08]])
    res = minimize(lambda p: -iou(p, dims, mask), best, method="Nelder-Mead",
                   options={"xatol": 0.2, "fatol": 1e-4, "initial_simplex": simplex})
    return res.x, -res.fun


def tip_of(tan, block):
    """Pusher point nearest the block outline (pixels) and its distance; NaN if no pusher is seen."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(tan)
    keep = np.zeros_like(tan)
    for k in range(1, n):
        if st[k, 4] >= 150:
            keep[lab == k] = 1
    if keep.sum() == 0 or block.sum() == 0:
        return np.array([np.nan, np.nan]), np.nan
    dist = cv2.distanceTransform(1 - block, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(keep)
    j = int(np.argmin(dist[ys, xs]))
    return np.array([xs[j], ys[j]], float), float(dist[ys[j], xs[j]])


def track_clip(frames, dims_full):
    dims = np.asarray(dims_full, float) / DS
    T, IOU, INS, TIP, TD = [], [], [], [], []
    prev = None
    for f in frames:
        block, tan = masks(np.asarray(f))
        small = cv2.resize(block, (block.shape[1] // DS, block.shape[0] // DS), interpolation=cv2.INTER_NEAREST)
        pose, q = fit_pose(small, dims, prev)
        if pose is None:
            T.append([np.nan] * 3); IOU.append(0.0); INS.append(0.0); prev = None
        else:
            full = np.array([pose[0] * DS, pose[1] * DS, pose[2]])
            # fraction of the template inside the image
            big = np.zeros((small.shape[0] + 400, small.shape[1] + 400), np.uint8)
            tp = render(pose + [200, 200, 0], dims, big.shape)
            inside = tp[200:-200, 200:-200].sum() / max(1, tp.sum())
            T.append(full); IOU.append(q); INS.append(inside); prev = pose
        tip, d = tip_of(tan, block)
        TIP.append(tip); TD.append(d)
    return dict(t=np.array(T), iou=np.array(IOU), inside=np.array(INS), tip=np.array(TIP), tip_dist=np.array(TD))


def fit_template(clips, n_frames=24):
    """Bar length, bar width, stem length, stem width (pixels) that best fit clean frames of all clips."""
    rng = np.random.default_rng(0)
    samples = []
    for c in clips:
        a = np.load(c, mmap_mode="r")
        for i in rng.choice(len(a), 10, replace=False):
            block, tan = masks(np.asarray(a[i]))
            _, d = tip_of(tan, block)
            if (not np.isfinite(d) or d > 60) and block.sum() > 20000:
                samples.append(cv2.resize(block, (block.shape[1] // DS, block.shape[0] // DS), interpolation=cv2.INTER_NEAREST))
    samples = samples[:n_frames]

    def score(d):
        return np.mean([fit_pose(m, np.asarray(d) / DS)[1] for m in samples])
    best = np.array([242.0, 72.0, 240.0, 72.0])
    for step in (16.0, 8.0, 4.0):
        for k in range(4):
            for s in (-step, step):
                d = best.copy(); d[k] += s
                if score(d) > score(best):
                    best = d
    return best, score(best), len(samples)


def clip_scale(clip, dims, n=8):
    """Camera height differs between clips: the factor that scales the template to this clip."""
    a = np.load(clip, mmap_mode="r")
    idx = np.linspace(0, len(a) - 1, 40).astype(int)
    ms = []
    for i in idx:
        block, tan = masks(np.asarray(a[i]))
        _, d = tip_of(tan, block)
        if (not np.isfinite(d) or d > 40) and block.sum() > 8000:
            ms.append(cv2.resize(block, (block.shape[1] // DS, block.shape[0] // DS), interpolation=cv2.INTER_NEAREST))
    ms = ms[:n]
    if not ms:
        return 1.0, 0.0
    best = max(np.arange(0.6, 1.61, 0.04), key=lambda k: np.mean([fit_pose(m, np.asarray(dims) * k / DS)[1] for m in ms]))
    fine = max(np.arange(best - 0.04, best + 0.041, 0.01), key=lambda k: np.mean([fit_pose(m, np.asarray(dims) * k / DS)[1] for m in ms]))
    return float(fine), float(np.mean([fit_pose(m, np.asarray(dims) * fine / DS)[1] for m in ms]))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames-dir", type=Path, required=True)
    p.add_argument("--fit-template", action="store_true")
    a = p.parse_args()
    clips = sorted(a.frames_dir.glob("clip??.npy"))
    tfile = a.frames_dir / "template.json"
    if a.fit_template:
        dims, q, n = fit_template(clips)
        tfile.write_text(json.dumps({"dims_px": dims.tolist(), "mean_iou": q, "n_frames": n}, indent=2))
        print("template", dims, "mean IoU", round(q, 3), "frames", n)
        return
    dims = json.loads(tfile.read_text())["dims_px"]
    scales = {}
    for c in clips:
        k, q = clip_scale(c, dims)
        scales[c.stem] = {"scale": k, "clean_iou": q}
        r = track_clip(np.load(c, mmap_mode="r"), np.asarray(dims) * k)
        r["scale"] = k
        np.savez(c.with_name(c.stem + "_track.npz"), **r)
        ok = (r["iou"] > 0.8) & (r["inside"] > 0.98)
        print(c.stem, "scale", round(k, 2), "frames", len(r["iou"]), "well tracked", int(ok.sum()), "median IoU", round(float(np.median(r["iou"])), 3),
              "pusher near block", int(np.sum(r["tip_dist"] < 6)))
    (a.frames_dir / "scales.json").write_text(json.dumps(scales, indent=2))


if __name__ == "__main__":
    main()
