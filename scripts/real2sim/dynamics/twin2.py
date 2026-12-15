# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Image twin v2: the refined camera (calib_refine.py) plus view-dependent appearance.
  * Each face colour varies smoothly over the image (lighting and lens fall-off): a quadratic in pixel position
    per channel, for the top face and for each side-face direction bin.
  * Edges are anti-aliased (4x supersampling) and blurred with the camera's own blur, fitted.
  * A soft contact shadow darkens the table around the T's base.
All appearance parameters are fitted on training-episode frames only; twin2.py --eval compares v1 and v2 on
frames of the held-out episodes.

    python scripts/real2sim/dynamics/twin2.py --fit     -> twin2_appearance.json
    python scripts/real2sim/dynamics/twin2.py --eval    -> twin2_gap.json
"""
import os as _os, sys, json, time
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
sys.path.insert(0, str(_P(__file__).parent))
import numpy as np, cv2, pandas as pd
from tcommon import BOXES, masks
from calib_refine import Camera, fit_pose, is_test

F = np.load(f'{D}/frames.npy', mmap_mode='r'); T = np.load(f'{D}/t_track.npy'); vf = np.load(f'{D}/vis_frac.npy')
S = np.stack(pd.read_parquet(f'{D}/data.parquet')['observation.state'])[:, :2]
S_H = np.load(f'{D}/s_h.npy'); SC, HT = float(S_H[0]), float(S_H[1])
TM = np.load(f'{D}/table_mask.npy') > 0
H, W, SS, NB = 240, 320, 4, 8
_c = np.load(f'{D}/camera_refined.npz')
CAM = Camera(float(_c['f']), float(_c['K'][0, 2]), float(_c['K'][1, 2]), float(_c['dist'][0]), float(_c['dist'][1]), _c['R'], _c['t'])
VV, UU = np.mgrid[0:H, 0:W]
BASIS = np.stack([np.ones((H, W)), UU / W - 0.5, VV / H - 0.5, (UU / W - 0.5) ** 2, (UU / W - 0.5) * (VV / H - 0.5), (VV / H - 0.5) ** 2], -1)


def faces(pose, cam=CAM):
    x, y, th = pose; c, si = np.cos(th), np.sin(th); out = []
    for (bx, by), (hx, hy) in BOXES:
        pts = np.array([[bx - hx, by - hy], [bx + hx, by - hy], [bx + hx, by + hy], [bx - hx, by + hy]]) * SC
        w = np.stack([x + c * pts[:, 0] - si * pts[:, 1], y + si * pts[:, 0] + c * pts[:, 1]], 1)
        out.append(('top', -1, np.c_[w, np.full(4, HT)], w))
        for k in range(4):
            a, b = w[k], w[(k + 1) % 4]
            n = np.array([b[1] - a[1], -(b[0] - a[0])]); n /= np.linalg.norm(n)
            if (cam.C[:2] - (a + b) / 2) @ n <= 0: continue
            az = np.arctan2(n[1], n[0]); bin_ = int(((az + np.pi) / (2 * np.pi)) * NB) % NB
            out.append(('side', bin_, np.array([[*a, 0], [*b, 0], [*b, HT], [*a, HT]]), None))
    return out


def face_layers(pose):
    """Anti-aliased coverage (H, W) float per face, painter's order; plus the base footprint mask."""
    layers, foot = [], np.zeros((H * SS, W * SS), np.uint8)
    for kind, b, P, w in sorted(faces(pose), key=lambda f: f[0] == 'top'):
        m = np.zeros((H * SS, W * SS), np.uint8)
        cv2.fillConvexPoly(m, np.round(CAM.project(P) * SS * 4).astype(np.int32), 255, shift=2)
        layers.append((kind, b, cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255))
        if kind == 'top':
            cv2.fillConvexPoly(foot, np.round(CAM.project(np.c_[w, np.zeros(4)]) * SS * 4).astype(np.int32), 255, shift=2)
    return layers, cv2.resize(foot, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


class Twin2:
    def __init__(self, params=None):
        p = params or json.load(open(f'{D}/twin2_appearance.json'))
        self.plate = np.load(f'{D}/plate.npy').astype(np.float32)
        self.coef = {k: np.array(v) for k, v in p['coef'].items()}            # 'top', 'side0'..'side7' -> (6, 3)
        self.blur, self.sh_s, self.sh_l = p['blur_px'], p['shadow_strength'], p['shadow_px']
        self.rod = np.array(p['rod']); self.rod_r = json.load(open(f'{D}/rod.json'))['rod_diameter_m'] / 2
        self.fields = {k: BASIS @ v for k, v in self.coef.items()}

    def colour(self, kind, b):
        k = 'top' if kind == 'top' else f'side{b}'
        return self.fields.get(k, self.fields['top'] * 0.75)

    def render(self, pose, pusher=None):
        layers, foot = face_layers(pose)
        img = self.plate.copy()
        if self.sh_s > 0:                                           # soft contact shadow around the base
            d = cv2.distanceTransform((foot < 0.5).astype(np.uint8), cv2.DIST_L2, 3)
            img *= (1 - self.sh_s * np.exp(-d / max(self.sh_l, 0.1)))[..., None]
        for kind, b, a in layers:
            img = img * (1 - a[..., None]) + self.colour(kind, b) * a[..., None]
        if pusher is not None:
            C = CAM.C; v = np.array([pusher[0] - C[0], pusher[1] - C[1]]); v /= np.linalg.norm(v); n = np.array([-v[1], v[0]]) * self.rod_r
            P = np.array([[pusher[0] + n[0], pusher[1] + n[1], 0], [pusher[0] - n[0], pusher[1] - n[1], 0],
                          [pusher[0] - n[0], pusher[1] - n[1], 0.18], [pusher[0] + n[0], pusher[1] + n[1], 0.18]])
            m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, np.round(CAM.project(P) * 4).astype(np.int32), 1, shift=2)
            img[m > 0] = self.rod
        if self.blur > 0.05:
            img = cv2.GaussianBlur(img, (0, 0), self.blur)
        return np.clip(img, 0, 255).astype(np.uint8)


def refit_pose(i):
    red, occ = masks(np.array(F[i])); return fit_pose(CAM, T[i, :3], red, occ == 0)[0]


def fit(n_frames=500, seed=0):
    t0 = time.time(); r = np.random.default_rng(seed)
    idx = r.choice(np.where(~is_test & (T[:, 3] >= 0.95) & (vf >= 0.9))[0], n_frames, replace=False)
    rows = {k: ([], []) for k in ['top'] + [f'side{b}' for b in range(NB)]}
    poses = {}
    for i in idx:
        img = np.array(F[i]).astype(np.float32); _, occ = masks(img.astype(np.uint8))
        pose = refit_pose(i); poses[int(i)] = pose
        layers, _ = face_layers(pose)
        cover = np.zeros((H, W), np.float32)
        for kind, b, a in reversed(layers):                       # visible part of each face (tops drawn last)
            vis = (a > 0.999) & (cover < 0.001) & (occ == 0)
            vis = cv2.erode(vis.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            cover = np.maximum(cover, a)
            if vis.sum() < 6: continue
            k = 'top' if kind == 'top' else f'side{b}'
            sel = np.flatnonzero(vis.ravel()); sel = sel[r.choice(len(sel), min(60, len(sel)), replace=False)]
            rows[k][0].append(BASIS.reshape(-1, 6)[sel]); rows[k][1].append(img.reshape(-1, 3)[sel])
    coef = {}
    for k, (X, Y) in rows.items():
        if len(X) < 20: continue
        X, Y = np.concatenate(X), np.concatenate(Y)
        w = np.ones(len(X))
        for _ in range(4):                                        # robust (IRLS, Huber-like) least squares
            B = np.linalg.lstsq(X * w[:, None], Y * w[:, None], rcond=None)[0]
            res = np.abs(Y - X @ B).mean(1); w = 1 / np.maximum(1, res / 8)
        coef[k] = B.tolist()
    old = json.load(open(f'{D}/twin_colours.json'))
    params = dict(coef=coef, blur_px=0.0, shadow_strength=0.0, shadow_px=2.0, rod=old['rod'])
    # camera blur and contact shadow: grid search on 60 of the frames
    sub = list(idx[:60]); best = None
    for blur in (0.0, 0.4, 0.6, 0.8, 1.0, 1.3):
        for s in (0.0, 0.08, 0.15, 0.25):
            for lam in ((2.0,) if s == 0 else (1.5, 3.0, 6.0)):
                tw = Twin2(dict(params, blur_px=blur, shadow_strength=s, shadow_px=lam)); err = []
                for i in sub:
                    real = np.array(F[i]).astype(np.float32); _, occ = masks(real.astype(np.uint8))
                    sim = tw.render(poses[int(i)], S[i]).astype(np.float32)
                    err.append(np.abs(real - sim)[TM & (occ == 0)].mean())
                e = float(np.mean(err))
                if best is None or e < best[0]: best = (e, blur, s, lam)
    params.update(blur_px=best[1], shadow_strength=best[2], shadow_px=best[3])
    params['fit'] = dict(frames=int(n_frames), episodes='training only', seconds=round(time.time() - t0))
    json.dump(params, open(f'{D}/twin2_appearance.json', 'w'), indent=1)
    print('fitted', {k: v for k, v in params.items() if k != 'coef'}, flush=True)
    return params


def gap(render_fn, idx, poses):
    ious, mae, psnr, edge = [], [], [], []
    for i in idx:
        real = np.array(F[i]); sim = render_fn(i, poses[i])
        rr, occ = masks(real); rs, _ = masks(sim)
        valid = TM & (occ == 0)
        ious.append(np.count_nonzero(rr & rs & valid) / max(np.count_nonzero((rr | rs) & valid), 1))
        d = np.abs(real.astype(np.float32) - sim.astype(np.float32))
        dv = d[valid]; mae.append(dv.mean()); psnr.append(10 * np.log10(255 ** 2 / max((dv ** 2).mean(), 1e-6)))
        band = (cv2.dilate(rr, np.ones((5, 5), np.uint8)) - cv2.erode(rr, np.ones((3, 3), np.uint8))) > 0
        e = d[band & valid]; edge.append(e.mean() if len(e) else np.nan)
    q = lambda a: round(float(np.nanmedian(a)), 3)
    return dict(red_mask_iou_median=q(ious), red_mask_iou_p10=round(float(np.percentile(ious, 10)), 4),
                pixel_mae_table_median=q(mae), psnr_table_median_db=q(psnr), pixel_mae_T_edges_median=q(edge))


def evaluate(n=600):
    from twin import Twin
    r = np.random.default_rng(5)
    idx = r.choice(np.where(is_test & (T[:, 3] >= 0.95) & (vf >= 0.6))[0], n, replace=False)
    tw1, tw2 = Twin(), Twin2()
    v1 = gap(lambda i, p: tw1.render(T[i, :3], S[i]), idx, {i: None for i in idx})
    poses = {i: refit_pose(i) for i in idx}
    v2 = gap(lambda i, p: tw2.render(p, S[i]), idx, poses)
    out = dict(frames=len(idx), split='held-out (test) episodes only; arm pixels and off-table pixels excluded', twin_v1=v1, twin_v2=v2,
               note='v1: first camera, one colour per face, hard edges. v2: refined camera, colours varying over the image, '
                    'anti-aliased edges with fitted camera blur, contact shadow; v2 poses re-fitted with the refined camera.')
    json.dump(out, open(f'{D}/twin2_gap.json', 'w'), indent=1); print(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    if '--fit' in sys.argv: fit()
    if '--eval' in sys.argv: evaluate()
