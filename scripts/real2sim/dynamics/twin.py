# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Image twin of the real Push-T camera: the clean table plate, the 3D T prism and the rod, drawn with the
calibrated camera. Face colours are learned from real frames (top face, and side faces by their facing direction)."""
import os as _os, sys, json
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
sys.path.insert(0, str(_P(__file__).parent))
import numpy as np, cv2
from tcommon import R, t, project, BOXES
S_H = np.load(f'{D}/s_h.npy'); SC, HT = float(S_H[0]), float(S_H[1])
CAM_C = -R.T @ t
NB = 8   # side-face colour bins by outward-normal azimuth

def faces(pose, s=SC, h=HT):
    """List of (kind, bin, 3D polygon) for the T prism: kind 'top' or 'side'."""
    x, y, th = pose; c, si = np.cos(th), np.sin(th); out = []
    for (bx, by), (hx, hy) in BOXES:
        pts = np.array([[bx - hx, by - hy], [bx + hx, by - hy], [bx + hx, by + hy], [bx - hx, by + hy]]) * s
        w = np.stack([x + c * pts[:, 0] - si * pts[:, 1], y + si * pts[:, 0] + c * pts[:, 1]], 1)
        out.append(('top', -1, np.c_[w, np.full(4, h)]))
        for k in range(4):
            a, b = w[k], w[(k + 1) % 4]
            n = np.array([b[1] - a[1], -(b[0] - a[0])]); n /= np.linalg.norm(n)      # outward (CCW polygon)
            mid = np.r_[(a + b) / 2, h / 2]
            if (CAM_C - mid)[:2] @ n <= 0: continue                                 # back face
            az = np.arctan2(n[1], n[0]); bin_ = int(((az + np.pi) / (2 * np.pi)) * NB) % NB
            out.append(('side', bin_, np.array([[*a, 0], [*b, 0], [*b, h], [*a, h]])))
    return out

def face_masks(pose, shape=(240, 320)):
    """Per-face masks with painter's order (sides first, then tops)."""
    ms = []
    fs = faces(pose)
    for kind, b, P in sorted(fs, key=lambda f: f[0] == 'top'):
        m = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(m, np.round(project(P) * 4).astype(np.int32), 1, shift=2)
        ms.append((kind, b, m))
    return ms

def rod_polygon(p, r, top=0.18):
    """Silhouette of a vertical rod of radius r at table point p, from z=0 to z=top."""
    C = CAM_C; v = np.array([p[0] - C[0], p[1] - C[1]]); v /= np.linalg.norm(v); n = np.array([-v[1], v[0]]) * r
    P = np.array([[p[0] + n[0], p[1] + n[1], 0], [p[0] - n[0], p[1] - n[1], 0], [p[0] - n[0], p[1] - n[1], top], [p[0] + n[0], p[1] + n[1], top]])
    return project(P)

class Twin:
    def __init__(self):
        self.plate = np.load(f'{D}/plate.npy')
        col = json.load(open(f'{D}/twin_colours.json'))
        self.top = np.array(col['top']); self.side = {int(k): np.array(v) for k, v in col['side'].items()}
        self.rod = np.array(col['rod']); self.rod_r = json.load(open(f'{D}/rod.json'))['rod_diameter_m'] / 2
    def render(self, pose, pusher=None):
        img = self.plate.astype(np.float32).copy()
        for kind, b, m in face_masks(pose):
            c = self.top if kind == 'top' else self.side.get(b, self.top * 0.6)
            img[m > 0] = c
        if pusher is not None:
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillConvexPoly(m, np.round(rod_polygon(pusher, self.rod_r) * 4).astype(np.int32), 1, shift=2)
            img[m > 0] = self.rod
        return np.clip(img, 0, 255).astype(np.uint8)

def learn_colours():
    """Median real colour of each face kind over unoccluded tracked frames."""
    import pandas as pd
    from tcommon import masks
    F = np.load(f'{D}/frames.npy', mmap_mode='r'); T = np.load(f'{D}/t_track.npy'); vf = np.load(f'{D}/vis_frac.npy')
    S = np.stack(pd.read_parquet(f'{D}/data.parquet')['observation.state'])[:, :2]
    Hm = np.load(f'{D}/H_robot2img.npy'); tips = cv2.perspectiveTransform(S[None].astype(np.float32), Hm)[0]
    good = np.where((T[:, 3] >= 0.97) & (vf >= 0.9))[0]
    rng = np.random.default_rng(0); good = rng.choice(good, 400, replace=False)
    acc = {'top': []}; acc.update({b: [] for b in range(NB)}); rod = []
    for i in good:
        img = np.array(F[i]); _, occ = masks(img)
        for kind, b, m in face_masks(T[i, :3]):
            inner = cv2.erode(m, np.ones((3, 3), np.uint8)) & (occ == 0)
            if inner.sum() < 5: continue
            acc['top' if kind == 'top' else b].append(np.median(img[inner > 0], axis=0))
        u, v = tips[i].astype(int)
        patch = img[max(v - 10, 0):v - 2, max(u - 2, 0):u + 3].reshape(-1, 3)
        if len(patch): rod.append(np.median(patch, axis=0))
    out = {'top': np.median(acc['top'], axis=0).tolist(), 'rod': np.median(rod, axis=0).tolist(),
           'side': {str(b): np.median(acc[b], axis=0).tolist() for b in range(NB) if len(acc[b]) >= 20}}
    json.dump(out, open(f'{D}/twin_colours.json', 'w'), indent=1); return out

if __name__ == '__main__':
    print(json.dumps(learn_colours()))
