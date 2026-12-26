"""Fit the real T's appearance (per-surface-point colour) from calibrated real Push-T frames.

Uses even frames for fitting and odd frames as held-out views: reports masked PSNR of the
re-rendered T against the real pixels, for learned colours and for a single flat colour, and
the silhouette IoU at full resolution. Writes real_t_points.npz (body-frame points, normals,
colours), appearance_eval.json and real_t_rerender.png. Run after calibrate_camera.py, in the
same folder, with this script's own folder on the path:

    cd runs/real_pusht && python ../../scripts/real2sim/fit_appearance.py

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""
import json, math, numpy as np, torch
from PIL import Image
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calibrate_camera.py')).read().split("ORIG = crop_origins(Rm)\nRc_ = crops(Rm, ORIG)\nwith torch.no_grad():")[0]
ns = {}; exec(src, ns)
d = torch.load('calib.pt', weights_only=True); cam = d['cam']; poses = d['poses']; keep = d['keep'].numpy(); S = d['S']
F = np.load('frames.npy')[keep]; M = np.load('red.npy')[keep]
Rc, pos, f = ns['camera'](cam); Rc, pos, f = Rc.numpy(), pos.numpy(), float(f) * S
H0, W0 = F.shape[1:3]

# surface samples of the T (body frame, z from 0 to 0.04) with outward normals
step = 0.003
pts, nrm = [], []
def rect(x0, x1, y0, y1):
    for x in np.arange(x0 + step / 2, x1, step):
        for y in np.arange(y0 + step / 2, y1, step):
            pts.append((x, y, 0.04)); nrm.append((0, 0, 1))
rect(-0.09, 0.09, 0.022, 0.066); rect(-0.022, 0.022, -0.11, 0.022)
outline = [(-0.09, 0.066), (0.09, 0.066), (0.09, 0.022), (0.022, 0.022), (0.022, -0.11), (-0.022, -0.11), (-0.022, 0.022), (-0.09, 0.022)]
for (xa, ya), (xb, yb) in zip(outline, outline[1:] + outline[:1]):
    L = math.hypot(xb - xa, yb - ya); n = (yb - ya, -(xb - xa)); n = (n[0] / L, n[1] / L)
    for s in np.arange(step / 2, L, step):
        for z in np.arange(step / 2, 0.04, step):
            pts.append((xa + (xb - xa) * s / L, ya + (yb - ya) * s / L, z)); nrm.append((n[0], n[1], 0))
pts, nrm = np.array(pts), np.array(nrm)
print('surface points', len(pts))

def world(i):
    x, y, th = poses[i].tolist(); c, s = math.cos(th), math.sin(th)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return pts @ Rz.T + np.array([x, y, 0]), nrm @ Rz.T

def proj(pw):
    pc = (pw - pos) @ Rc.T
    return W0 / 2 + f * pc[:, 0] / pc[:, 2], H0 / 2 + f * pc[:, 1] / pc[:, 2], pc[:, 2]

def visible(i):
    pw, nw = world(i); u, v, z = proj(pw)
    facing = ((pos - pw) * nw).sum(1) > 0
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    inb = (ui >= 0) & (ui < W0) & (vi >= 0) & (vi < H0)
    # z-buffer at pixel level among facing points
    zb = np.full((H0, W0), np.inf); idx = np.where(facing & inb)[0]
    order = idx[np.argsort(z[idx])]
    vis = np.zeros(len(pts), bool)
    for k in order:
        if z[k] <= zb[vi[k], ui[k]] + 0.004:
            zb[vi[k], ui[k]] = min(zb[vi[k], ui[k]], z[k]); vis[k] = True
    return vis, ui, vi, z

train = np.arange(0, len(F), 2); test = np.arange(1, len(F), 2)
samples = [[] for _ in pts]
for i in train:
    vis, ui, vi, _ = visible(i)
    for k in np.where(vis)[0]:
        if M[i][vi[k], ui[k]]:
            samples[k].append(F[i][vi[k], ui[k]])
seen = np.array([len(s) > 0 for s in samples])
col = np.array([np.median(np.array(s), 0) if len(s) else [0, 0, 0] for s in samples], float) / 255
mean_red = col[seen].mean(0)
col[~seen] = mean_red
print('points seen', seen.mean(), 'mean colour', (mean_red * 255).round())

def render(i, colours):
    vis, ui, vi, z = visible(i)
    img = np.zeros((H0, W0, 3)); a = np.zeros((H0, W0), bool)
    for k in np.where(vis)[0]:
        for dy in (0, 1):
            for dx in (0, 1):
                y, x = vi[k] + dy, ui[k] + dx
                if 0 <= y < H0 and 0 <= x < W0:
                    img[y, x] = colours[k]; a[y, x] = True
    return img, a

res = {'learned': [], 'flat_mean': [], 'iou': []}
flat = np.tile(mean_red, (len(pts), 1))
for i in test:
    m = M[i]
    img, a = render(i, col); img_f, _ = render(i, flat)
    both = a & m
    real = F[i].astype(float) / 255
    for key, im in [('learned', img), ('flat_mean', img_f)]:
        mse = ((im[both] - real[both]) ** 2).mean()
        res[key].append(10 * math.log10(1 / mse))
    res['iou'].append((a & m).sum() / (a | m).sum())
out = {k: float(np.mean(v)) for k, v in res.items()}
out.update({'n_train_frames': int(len(train)), 'n_test_frames': int(len(test)), 'surface_points': int(len(pts)),
            'points_seen': float(seen.mean()), 'focal_px_full_res': f, 'camera_pos': pos.tolist()})
print(json.dumps(out, indent=1))
json.dump(out, open('appearance_eval.json', 'w'), indent=1)
np.savez('real_t_points.npz', pts=pts, nrm=nrm, col=col, seen=seen)
# figure: real | re-rendered (learned colours over the real frame) for 4 held-out frames
rows = []
for i in test[:4]:
    img, a = render(i, col); comp = F[i].copy(); comp[a] = (img[a] * 255).astype(np.uint8)
    rows.append(np.concatenate([F[i], comp], 1))
Image.fromarray(np.concatenate(rows, 0)).save('real_t_rerender.png')
