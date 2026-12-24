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
PUSHER = "tan"  # pusher colour: "tan" (wooden stick, finger) or "teal" (round plastic rod)


def masks(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = h[..., 0], h[..., 1], h[..., 2]
    red = ((((hue < 10) | (hue > 165)) & (sat > 90) & (val > 40))
           # glare turns parts of the box pink: lower saturation, but only in the narrow red band (not skin)
           | (((hue < 4) | (hue > 160)) & (sat > 45) & (val > 100))
           # shaded faces are dark maroon
           | (((hue < 12) | (hue > 160)) & (sat > 50) & (val > 25) & (val < 120))).astype(np.uint8)
    global GLARE
    GLARE = ((sat < 70) & (val > 150)).astype(np.uint8)  # bright, colourless: glare on the tape, or paper
    if PUSHER == "teal":
        tan = ((h[..., 0] > 75) & (h[..., 0] < 108) & (h[..., 1] > 40) & (h[..., 2] > 50)).astype(np.uint8)
    else:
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


GLARE = None  # bright colourless pixels of the last frame given to masks()
PRISM_K = 1.0  # image scale of the box's top face relative to its footprint (perspective); 1 = flat


def render(pose, dims, shape, k=None):
    """Silhouette of the box seen from above: footprint, top face (scaled by k about the image centre)
    and the side walls between them."""
    k = PRISM_K if k is None else k
    m = np.zeros(shape, np.uint8)
    c = np.array([shape[1] / 2, shape[0] / 2])
    for P in t_polys(pose, dims):
        polys = [P]
        if k != 1.0:
            Q = c + k * (P - c)
            polys.append(Q)
            polys += [np.array([P[i], P[(i + 1) % 4], Q[(i + 1) % 4], Q[i]]) for i in range(4)]
        for poly in polys:
            cv2.fillPoly(m, [np.round(poly * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
    return m


def iou(pose, dims, mask, glare=None):
    """Overlap of the template with the block mask, not counting template pixels on glare."""
    r = render(pose, dims, mask.shape) > 0
    m = mask > 0
    inter = np.logical_and(r, m).sum()
    union = np.logical_or(r, m)
    if glare is not None:
        union &= ~((glare > 0) & ~m)
    return inter / max(1, union.sum())


def score(pose, dims, mask, glare):
    """Fit score: how much of the block mask the template covers, minus template pixels on clearly
    non-block, non-glare pixels. Glare on the box's tape is neither rewarded nor punished."""
    r = render(pose, dims, mask.shape) > 0
    m = mask > 0
    cover = np.logical_and(r, m).sum() / max(1, m.sum())
    bad = (r & ~m & ~(glare > 0)).sum() / max(1, r.sum())
    out = (r & ~m).sum() / max(1, r.sum())
    return cover - 0.5 * bad - 0.1 * out


def fit_pose(mask, dims, init=None, glare=None):
    """Best T pose for a (downscaled) block mask. Returns the pose and its glare-tolerant IoU."""
    ys, xs = np.nonzero(mask)
    if xs.size < 200:
        return None, 0.0
    g = np.zeros_like(mask) if glare is None else glare
    f = lambda p: score(p, dims, mask, g)  # noqa: E731
    cands = []
    if init is not None:
        cands.append(np.asarray(init, float))
    if init is None or f(cands[0]) < 0.85:
        cx, cy = xs.mean(), ys.mean()
        for yaw in np.deg2rad(np.arange(0, 360, 10)):
            for dx in (-20, 0, 20):
                for dy in (-20, 0, 20):
                    cands.append(np.array([cx + dx, cy + dy, yaw]))
    best = max(cands, key=f)
    simplex = np.array([best, best + [3, 0, 0], best + [0, 3, 0], best + [0, 0, 0.08]])
    res = minimize(lambda p: -f(p), best, method="Nelder-Mead",
                   options={"xatol": 0.2, "fatol": 1e-4, "initial_simplex": simplex})
    return res.x, iou(res.x, dims, mask, g)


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
    d = float(dist[ys[j], xs[j]])
    if PUSHER == "teal":
        # a round rod: the centre of its end is the mean of the rod pixels near the point nearest the block
        r = np.hypot(xs - xs[j], ys - ys[j]) < 14
        return np.array([xs[r].mean(), ys[r].mean()], float), d
    return np.array([xs[j], ys[j]], float), d


def track_clip(frames, dims_full):
    dims = np.asarray(dims_full, float) / DS
    T, IOU, INS, TIP, TD = [], [], [], [], []
    prev = None
    for f in frames:
        block, tan = masks(np.asarray(f))
        small = cv2.resize(block, (block.shape[1] // DS, block.shape[0] // DS), interpolation=cv2.INTER_NEAREST)
        gsmall = cv2.resize(GLARE, (block.shape[1] // DS, block.shape[0] // DS), interpolation=cv2.INTER_NEAREST)
        pose, q = fit_pose(small, dims, prev, gsmall)
        if pose is None:
            T.append([np.nan] * 3); IOU.append(0.0); INS.append(0.0); prev = None
        else:
            full = np.array([pose[0] * DS, pose[1] * DS, pose[2]])
            # fraction of the template inside the image
            big = np.zeros((small.shape[0] + 400, small.shape[1] + 400), np.uint8)
            tp = render(pose + [200, 200, 0], dims, big.shape, k=1.0)
            inside = tp[200:-200, 200:-200].sum() / max(1, tp.sum())
            T.append(full); IOU.append(q); INS.append(inside); prev = pose
        tip, d = tip_of(tan, block)
        TIP.append(tip); TD.append(d)
    return dict(t=np.array(T), iou=np.array(IOU), inside=np.array(INS), tip=np.array(TIP), tip_dist=np.array(TD))


def fit_template(clips, n_frames=24, ratios=None):
    """Bar length, bar width, stem length, stem width (pixels) that best fit clean frames of all clips."""
    rng = np.random.default_rng(0)
    samples = []
    for c in clips:
        a = np.load(c, mmap_mode="r")
        for i in rng.choice(len(a), 10, replace=False):
            block, tan = masks(np.asarray(a[i]))
            _, d = tip_of(tan, block)
            if (not np.isfinite(d) or d > 60) and block.sum() > 20000:
                samples.append((cv2.resize(block, (block.shape[1] // DS, block.shape[0] // DS), interpolation=cv2.INTER_NEAREST),
                                cv2.resize(GLARE, (block.shape[1] // DS, block.shape[0] // DS), interpolation=cv2.INTER_NEAREST)))
    samples = samples[:n_frames]

    def score(d):
        return np.mean([fit_pose(m, np.asarray(d) / DS, None, g)[1] for m, g in samples])
    global PRISM_K
    best = np.array([242.0, 72.0, 240.0, 72.0])
    best_k, best_q = 1.0, -1.0
    for k in (1.0, 1.04, 1.08, 1.12, 1.16, 1.2):
        PRISM_K = k
        if score(best) > best_q:
            best_k, best_q = k, score(best)
    PRISM_K = best_k
    if ratios is not None:      # measured box: only the overall size in pixels is fitted
        r = np.asarray(ratios, float) / ratios[0]
        best = max((L * r for L in np.arange(180, 300, 6)), key=score)
        best = max((L * r for L in np.arange(best[0] - 6, best[0] + 6.1, 2)), key=score)
    else:
        for step in (16.0, 8.0, 4.0):
            for k in range(4):
                for s in (-step, step):
                    d = best.copy(); d[k] += s
                    if score(d) > score(best):
                        best = d
    for k in np.arange(best_k - 0.03, best_k + 0.031, 0.01):
        PRISM_K = float(k)
        if score(best) > best_q:
            best_k, best_q = float(k), score(best)
    PRISM_K = best_k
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
            ms.append((cv2.resize(block, (block.shape[1] // DS, block.shape[0] // DS), interpolation=cv2.INTER_NEAREST),
                       cv2.resize(GLARE, (block.shape[1] // DS, block.shape[0] // DS), interpolation=cv2.INTER_NEAREST)))
    ms = ms[:n]
    if not ms:
        return 1.0, 0.0
    q = lambda k: np.mean([fit_pose(m, np.asarray(dims) * k / DS, None, g)[1] for m, g in ms])  # noqa: E731
    best = max(np.arange(0.7, 1.31, 0.05), key=q)
    fine = max(np.arange(best - 0.04, best + 0.041, 0.02), key=q)
    return float(fine), float(q(fine))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames-dir", type=Path, required=True)
    p.add_argument("--fit-template", action="store_true")
    p.add_argument("--pusher", choices=("tan", "teal"), default="tan", help="Pusher colour.")
    p.add_argument("--dims-cm", type=float, nargs=4, default=None, metavar=("BAR_L", "BAR_W", "STEM_L", "STEM_W"),
                   help="Measured box: bar length and width, stem length (below the bar) and width; fixes the template's proportions.")
    a = p.parse_args()
    global PUSHER, PRISM_K
    PUSHER = a.pusher
    clips = sorted(a.frames_dir.glob("clip??.npy"))
    tfile = a.frames_dir / "template.json"
    if a.fit_template:
        dims, q, n = fit_template(clips, ratios=a.dims_cm)
        tfile.write_text(json.dumps({"dims_px": dims.tolist(), "dims_cm": a.dims_cm, "prism_k": PRISM_K, "mean_iou": q,
                                     "n_frames": n}, indent=2))
        print("template", dims, "prism k", round(PRISM_K, 3), "mean IoU", round(q, 3), "frames", n)
        return
    tj = json.loads(tfile.read_text())
    dims = tj["dims_px"]
    PRISM_K = tj.get("prism_k", 1.0)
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
