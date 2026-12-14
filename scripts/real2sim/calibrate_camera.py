"""Calibrate the fixed camera of the real Push-T videos and every frame's T pose from silhouettes.

Analysis by synthesis: a point model of Modo's T (same dimensions, so metric scale is Modo's) is
projected through a look-at pinhole camera; camera (target, distance, elevation, azimuth, focal)
and per-frame planar T poses (x, y, yaw) are fitted with Adam so the soft silhouettes match the
red-T masks, with periodic yaw/translation re-search for poorly fitted frames. Run from the
folder that fetch_real_pusht.py wrote (frames.npy, red.npy); writes calib.pt.

    cd runs/real_pusht && ITERS=600 EVERY=200 python ../../scripts/real2sim/calibrate_camera.py

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""
import math, numpy as np, torch
torch.manual_seed(0)
F = np.load('frames.npy'); R = np.load('red.npy')
H0, W0 = R.shape[1:]
S = 4  # downsample factor
H, W = H0 // S, W0 // S
Rm = torch.tensor(R.reshape(len(R), H, S, W, S).mean((2, 4)), dtype=torch.float32)
area = Rm.flatten(1).sum(1)
med = area.median()
keep = ((area > 0.8 * med) & (area < 1.25 * med)).nonzero().squeeze(1)
print('frames', len(R), 'kept', len(keep))
Rm = Rm[keep]

# Modo T (metres): bar 0.18 x 0.044 at y=+0.044, stem 0.044 x 0.132 at y=-0.044, height 0.04
def t_points(step=0.012):
    pts = []
    for cx, cy, hx, hy in [(0, 0.044, 0.09, 0.022), (0, -0.044, 0.022, 0.066)]:
        xs = np.arange(-hx, hx + 1e-9, step); ys = np.arange(-hy, hy + 1e-9, step); zs = np.arange(0, 0.0401, step)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
        pts.append(np.stack([X.ravel() + cx, Y.ravel() + cy, Z.ravel()], 1))
    return torch.tensor(np.concatenate(pts), dtype=torch.float32)
P = t_points()
print('points', len(P))

def look_at(cam_pos, target):
    f = target - cam_pos; f = f / f.norm()
    up = torch.tensor([0., 0., 1.])
    r = torch.linalg.cross(f, up); r = r / r.norm()
    u = torch.linalg.cross(r, f)
    return torch.stack([r, -u, f])  # rows: x right, y down, z forward (OpenCV)

# camera params: target (tx, ty), distance, elevation, azimuth, log focal
cam = torch.tensor([0.0, 0.0, 1.1, math.radians(55), math.radians(-90), math.log(90.0)], requires_grad=True)

def camera(c):
    tx, ty, d, el, az, lf = c
    tgt = torch.stack([tx, ty, torch.tensor(0.)])
    pos = tgt + d * torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)])
    return look_at(pos, tgt), pos, torch.exp(lf)

def project(pw, c):
    Rc, pos, f = camera(c)
    pc = (pw - pos) @ Rc.T
    u = W / 2 + f * pc[..., 0] / pc[..., 2]
    v = H / 2 + f * pc[..., 1] / pc[..., 2]
    return u, v

def place(pose):  # pose (B,3): x, y, yaw -> world points (B,N,3)
    c, s = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
    x = P[None, :, 0] * c[:, None] - P[None, :, 1] * s[:, None] + pose[:, 0:1]
    y = P[None, :, 0] * s[:, None] + P[None, :, 1] * c[:, None] + pose[:, 1:2]
    return torch.stack([x, y, P[None, :, 2].expand_as(x)], -1)

CH, CW = 36, 44
ys_all, xs_all = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing='ij')
def crop_origins(masks):
    o = []
    for m in masks:
        yy, xx = torch.nonzero(m > 0.5, as_tuple=True)
        cy, cx = int(yy.float().mean()), int(xx.float().mean())
        o.append((min(max(cy - CH // 2, 0), H - CH), min(max(cx - CW // 2, 0), W - CW)))
    return torch.tensor(o)
ORIG = None
gy, gx = torch.meshgrid(torch.arange(CH) + 0.5, torch.arange(CW) + 0.5, indexing='ij')
def crops(masks, orig):
    return torch.stack([m[o[0]:o[0] + CH, o[1]:o[1] + CW] for m, o in zip(masks, orig)])
def silhouette(pose, c, orig, sigma=0.55):
    u, v = project(place(pose), c)  # (B,N)
    px = gx.reshape(1, -1, 1) + orig[:, 1].reshape(-1, 1, 1)
    py = gy.reshape(1, -1, 1) + orig[:, 0].reshape(-1, 1, 1)
    d2 = (px - u[:, None]) ** 2 + (py - v[:, None]) ** 2
    return (1 - torch.exp(-0.7 * torch.exp(-0.5 * d2 / sigma ** 2).sum(-1))).reshape(len(pose), CH, CW)

def unproject_plane(uv, c):
    Rc, pos, f = camera(c)
    ray = torch.stack([(uv[:, 0] - W / 2) / f, (uv[:, 1] - H / 2) / f, torch.ones(len(uv))], 1) @ Rc
    t = -pos[2] / ray[:, 2]
    return pos[None, :2] + t[:, None] * ray[:, :2]

def init_poses(c):
    with torch.no_grad():
        cy, cx = [], []
        for m in Rm:
            yy, xx = torch.nonzero(m > 0.5, as_tuple=True); cy.append(yy.float().mean() + 0.5); cx.append(xx.float().mean() + 0.5)
        xy = unproject_plane(torch.stack([torch.tensor(cx), torch.tensor(cy)], 1), c)
        best = torch.zeros(len(Rm)); yaw = torch.zeros(len(Rm))
        for th in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            pose = torch.cat([xy, torch.full((len(Rm), 1), th)], 1)
            sil = torch.cat([silhouette(pose[i:i + 8], c, ORIG[i:i + 8]) for i in range(0, len(Rm), 8)])
            iou = (sil * Rc_).flatten(1).sum(1) / ((sil + Rc_ - sil * Rc_).flatten(1).sum(1))
            upd = iou > best; best[upd] = iou[upd]; yaw[upd] = th
        return torch.cat([xy, yaw[:, None]], 1), best

ORIG = crop_origins(Rm)
Rc_ = crops(Rm, ORIG)
with torch.no_grad():
    for _ in range(4):
        p0, _i = init_poses(cam)
        sil = torch.cat([silhouette(p0[i:i + 8], cam, ORIG[i:i + 8]) for i in range(0, len(Rm), 8)])
        ratio = (Rc_ > 0.5).float().sum() / (sil > 0.5).float().sum()
        cam[5] += 0.5 * torch.log(ratio)
        print('focal scale ratio', round(ratio.item(), 3), 'f', round(torch.exp(cam[5]).item(), 1), 'IoU', round(_i.mean().item(), 3))
poses, iou0 = init_poses(cam)
print('init IoU', iou0.mean().item())
poses = poses.clone().requires_grad_(True)
opt = torch.optim.Adam([{'params': [cam], 'lr': 0.01}, {'params': [poses], 'lr': 0.004}])
import time; t0=time.time()  # noqa: E402
for it in range(1, int(__import__("os").environ.get("ITERS","600"))+1):
    b = torch.randint(0, len(Rm), (24,))
    sil = silhouette(poses[b], cam, ORIG[b])
    loss = ((sil - Rc_[b]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if it % int(__import__("os").environ.get("EVERY","100")) == 0:
        with torch.no_grad():
            sil = torch.cat([silhouette(poses[i:i + 8], cam, ORIG[i:i + 8]) for i in range(0, len(Rm), 8)])
            s = sil > 0.5; m = Rc_ > 0.5
            iou = (s & m).flatten(1).sum(1).float() / (s | m).flatten(1).sum(1).float()
        with torch.no_grad():
            bad = (iou < 0.7).nonzero().squeeze(1)
            if len(bad):
                xy0 = poses[bad, :2].clone(); best = iou[bad].clone(); newp = poses[bad].clone()
                for th in np.linspace(-math.pi, math.pi, 36, endpoint=False):
                    for dx, dy in [(0, 0), (0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02)]:
                        cand = torch.cat([xy0 + torch.tensor([dx, dy]), torch.full((len(bad), 1), th)], 1)
                        sc = torch.cat([silhouette(cand[i:i + 8], cam, ORIG[bad][i:i + 8]) for i in range(0, len(bad), 8)])
                        m2 = Rc_[bad] > 0.5; s2 = sc > 0.5
                        ci = (s2 & m2).flatten(1).sum(1).float() / (s2 | m2).flatten(1).sum(1).float()
                        upd = ci > best; best[upd] = ci[upd]; newp[upd] = cand[upd]
                poses.data[bad] = newp
                print('  re-searched', len(bad), 'frames, mean IoU there', round(best.mean().item(), 3))
        torch.save({'cam': cam.detach(), 'poses': poses.detach(), 'keep': keep, 'iou': iou, 'S': S, 'ORIG': ORIG}, 'calib.pt')
        print(it, round(time.time()-t0), round(loss.item(), 4), 'IoU mean', round(iou.mean().item(), 3), 'median', round(iou.median().item(), 3),
              'cam', [round(x, 3) for x in cam.detach().tolist()], flush=True)
torch.save({'cam': cam.detach(), 'poses': poses.detach(), 'keep': keep, 'iou': iou, 'S': S}, 'calib.pt')
