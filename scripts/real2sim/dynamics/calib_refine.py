# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Finer camera calibration. The first camera (calibrate.py) assumed the principal point at the image
centre and no lens distortion. Here focal length, principal point and radial distortion (k1, k2) are fitted.
For each candidate intrinsic set the extrinsics follow from the pusher-tip detections (undistorted, then a
plane homography), and the candidate is scored by how well the T prism's silhouette matches the real red
mask on clean frames of the training episodes, re-fitting each frame's T pose. The T's height is what
makes the intrinsics observable.

    python scripts/real2sim/dynamics/calib_refine.py      -> camera_refined.npz, calib_refine.json
"""
import os as _os, sys, json, time
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
sys.path.insert(0, str(_P(__file__).parent))
import numpy as np, cv2, pandas as pd
from scipy.optimize import minimize
from tcommon import masks, BOXES

F = np.load(f'{D}/frames.npy', mmap_mode='r'); T = np.load(f'{D}/t_track.npy'); vf = np.load(f'{D}/vis_frac.npy')
TIP = np.load(f'{D}/tip_px.npy')
d = pd.read_parquet(f'{D}/data.parquet'); S = np.stack(d['observation.state'])[:, :2]; EP = d.episode_index.values
S_H = np.load(f'{D}/s_h.npy'); SC, HT = float(S_H[0]), float(S_H[1])
rng = np.random.default_rng(0); eps = np.unique(EP); test_eps = set(rng.choice(eps, int(0.3 * len(eps)), replace=False))
is_test = np.array([e in test_eps for e in EP])
W, H = 320, 240


class Camera:
    def __init__(self, f, cx, cy, k1, k2, R, t):
        self.f, self.cx, self.cy, self.k1, self.k2, self.R, self.t = f, cx, cy, k1, k2, R, t
        self.K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        self.C = -R.T @ t

    def project(self, P):
        Xc = P @ self.R.T + self.t
        x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
        r2 = x * x + y * y; g = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return np.stack([self.f * x * g + self.cx, self.f * y * g + self.cy], 1)

    def save(self, path):
        np.savez(path, K=self.K, R=self.R, t=self.t, f=self.f, dist=np.array([self.k1, self.k2]))


def undistort(uv, f, cx, cy, k1, k2):
    x = (uv[:, 0] - cx) / f; y = (uv[:, 1] - cy) / f; xu, yu = x.copy(), y.copy()
    for _ in range(8):
        r2 = xu * xu + yu * yu; g = 1 + k1 * r2 + k2 * r2 * r2
        xu, yu = x / g, y / g
    return np.stack([xu, yu], 1)


_cand = np.where(~np.isnan(TIP[:, 0]) & ~is_test)[0]
_H0 = np.load(f'{D}/H_robot2img.npy')        # inliers chosen once with the first homography (2 px); detections include other dark blobs
_e0 = np.linalg.norm(cv2.perspectiveTransform(S[_cand][None].astype(np.float32), _H0)[0] - TIP[_cand], axis=1)
TIP_OK = _cand[_e0 < 3.0]


def camera_from(f, cx, cy, k1, k2):
    """Extrinsics from tip detections for given intrinsics (robot plane z=0 -> normalised image)."""
    n = undistort(TIP[TIP_OK], f, cx, cy, k1, k2)
    Hn, _ = cv2.findHomography(S[TIP_OK].astype(np.float64), n, 0)
    M = Hn / (0.5 * (np.linalg.norm(Hn[:, 0]) + np.linalg.norm(Hn[:, 1])))
    if M[2, 2] < 0: M = -M
    r1, r2 = M[:, 0] / np.linalg.norm(M[:, 0]), M[:, 1]
    r2 = r2 - r1 * (r1 @ r2); r2 /= np.linalg.norm(r2); R = np.stack([r1, r2, np.cross(r1, r2)], 1)
    cam = Camera(f, cx, cy, k1, k2, R, M[:, 2])
    err = np.linalg.norm(cam.project(np.c_[S[TIP_OK], np.zeros(len(TIP_OK))]) - TIP[TIP_OK], axis=1)
    return cam, float(np.median(err))


def t_mask(cam, pose, shape=(H, W)):
    x, y, th = pose; c, si = np.cos(th), np.sin(th); m = np.zeros(shape, np.uint8)
    for (bx, by), (hx, hy) in BOXES:
        pts = np.array([[bx - hx, by - hy], [bx + hx, by - hy], [bx + hx, by + hy], [bx - hx, by + hy]]) * SC
        w = np.stack([x + c * pts[:, 0] - si * pts[:, 1], y + si * pts[:, 0] + c * pts[:, 1]], 1)
        P = np.concatenate([np.c_[w, np.zeros(4)], np.c_[w, np.full(4, HT)]])
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(cam.project(P) * 4).astype(np.int32)), 1, shift=2)
    return m


def frame_iou(cam, pose, red, valid):
    m = t_mask(cam, pose)
    return np.count_nonzero(m & red) / max(np.count_nonzero((m | red) & valid), 1)


def fit_pose(cam, pose0, red, valid):
    f = lambda q: -frame_iou(cam, q, red, valid)
    p0 = np.asarray(pose0, float)
    simplex = np.vstack([p0, p0 + [0.004, 0, 0], p0 + [0, 0.004, 0], p0 + [0, 0, 0.02]])
    r = minimize(f, p0, method='Nelder-Mead', options=dict(xatol=2e-4, fatol=1e-4, maxiter=80, initial_simplex=simplex))
    return r.x, -r.fun


_POOL = np.random.default_rng(3).permutation(np.where(~is_test & (T[:, 3] >= 0.95) & (vf >= 0.9))[0])


def load_frames(n=120, offset=0):
    """Disjoint slices of one shuffled pool of clean training-episode frames."""
    idx = _POOL[offset:offset + n]
    out = []
    for i in idx:
        red, occ = masks(np.array(F[i])); out.append((i, red, occ == 0))
    return out


def score(params, frames):
    f, cx, cy, k1, k2 = params
    cam, tip_err = camera_from(f, cx, cy, k1, k2)
    ious = [fit_pose(cam, T[i, :3], red, valid)[1] for i, red, valid in frames]
    return float(np.mean(ious)), tip_err, cam


if __name__ == '__main__':
    t0 = time.time()
    fit_fr, held = load_frames(120, 0), load_frames(200, 120)
    old = np.load(f'{D}/camera.npz'); f0 = float(old['f'])
    base = [f0, 160.0, 120.0, 0.0, 0.0]
    iou0, tip0, cam0 = score(base, held)
    print(f'first camera: f {f0:.1f}  held-out silhouette IoU {iou0:.4f}  tip error {tip0:.2f} px  ({time.time() - t0:.0f}s)', flush=True)
    scale = np.array([20.0, 8.0, 8.0, 0.1, 0.1])
    def obj(z):
        s, tip, _ = score(np.array(base) + z * scale, fit_fr)
        return -s + 0.02 * max(0.0, tip - 1.0)      # keep the tip reprojection within 1 px
    simplex = np.vstack([np.zeros(5), 0.5 * np.eye(5)])           # steps: f 10 px, centre 4 px, k1/k2 0.05
    res = minimize(obj, np.zeros(5), method='Nelder-Mead', options=dict(maxiter=160, xatol=0.01, fatol=2e-5, initial_simplex=simplex))
    best = np.array(base) + res.x * scale
    iou1, tip1, cam1 = score(best, held)
    print('optimiser:', res.nit, 'iterations,', res.nfev, 'evaluations', flush=True)
    print(f'refined: f {best[0]:.1f} c ({best[1]:.1f},{best[2]:.1f}) k1 {best[3]:.4f} k2 {best[4]:.4f}  held-out IoU {iou1:.4f}  tip error {tip1:.2f} px  ({time.time() - t0:.0f}s)', flush=True)
    cam1.save(f'{D}/camera_refined.npz')
    out = dict(first_camera=dict(f=round(f0, 2), cx=160.0, cy=120.0, k1=0.0, k2=0.0, heldout_silhouette_iou=round(iou0, 4), tip_reproj_px_median=round(tip0, 3)),
               refined_camera=dict(f=round(best[0], 2), cx=round(best[1], 2), cy=round(best[2], 2), k1=round(best[3], 5), k2=round(best[4], 5),
                                   heldout_silhouette_iou=round(iou1, 4), tip_reproj_px_median=round(tip1, 3),
                                   camera_centre_m=cam1.C.round(4).tolist()),
               frames=dict(fit=len(fit_fr), heldout=len(held), note='training-episode frames with the T fully visible; each frame\'s pose re-fitted for each camera'))
    json.dump(out, open(f'{D}/calib_refine.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
