# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Sim-to-real perception test: a small CNN reads the T pose (x, y, yaw) from one camera image.
Trained only on image-twin renders (with and without randomisation), tested on real frames of held-out episodes
against the tracker's labels. A reference model is trained the same way on real frames of the training episodes.

    python scripts/real2sim/dynamics/sim2real_pose.py [n_train_images] [epochs]
"""
import os as _os, sys, json, time
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
sys.path.insert(0, str(_P(__file__).parent))
import numpy as np, cv2, pandas as pd, torch, torch.nn as nn
from twin import Twin
from segments import wrap
torch.set_num_threads(2); torch.manual_seed(0)
H_IN, W_IN = 96, 128
CEN, SPAN = np.array([0.53, 0.0]), 0.30
F = np.load(f'{D}/frames.npy', mmap_mode='r'); T = np.load(f'{D}/t_track.npy'); vf = np.load(f'{D}/vis_frac.npy')
d = pd.read_parquet(f'{D}/data.parquet'); S = np.stack(d['observation.state'])[:, :2]; ep = d.episode_index.values
rng = np.random.default_rng(0); eps = np.unique(ep); test_eps = set(rng.choice(eps, int(0.3 * len(eps)), replace=False))  # same split as segments.py
is_test = np.array([e in test_eps for e in ep])
conf = (T[:, 3] >= 0.95) & (vf >= 0.6)
def prep(img): return cv2.resize(img, (W_IN, H_IN), interpolation=cv2.INTER_AREA)
def label(p): return np.array([(p[0] - CEN[0]) / SPAN, (p[1] - CEN[1]) / SPAN, np.cos(p[2]), np.sin(p[2])], np.float32)

def randomise(img, r):
    img = img.astype(np.float32)
    # camera / exposure: gain, offset, per-channel tint, blur, noise, small shift
    img = img * r.uniform(0.75, 1.25) + r.uniform(-25, 25); img *= r.uniform(0.9, 1.1, 3)
    if r.random() < 0.5: img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.3, 1.2))
    M = np.float32([[1, 0, r.uniform(-4, 4)], [0, 1, r.uniform(-4, 4)]]); img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
    # occluders: grey / blue-grey blobs from the top edge (an arm), random dark shadows
    for _ in range(r.integers(0, 3)):
        x0 = r.uniform(0, 320); w = r.uniform(20, 70); y1 = r.uniform(60, 200)
        poly = np.array([[x0, 0], [x0 + w, 0], [x0 + w * r.uniform(0.6, 1.4) + r.uniform(-40, 40), y1], [x0 + r.uniform(-40, 40), y1]], np.int32)
        cv2.fillConvexPoly(img, poly, tuple(float(v) for v in r.choice([[140, 150, 155], [120, 160, 180], [90, 95, 100], [60, 60, 65]]) * r.uniform(0.8, 1.2)))
    if r.random() < 0.5:
        sh = np.zeros(img.shape[:2], np.float32); cv2.ellipse(sh, (int(r.uniform(0, 320)), int(r.uniform(80, 240))), (int(r.uniform(15, 60)), int(r.uniform(8, 30))), r.uniform(0, 180), 0, 360, 1, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 6); img *= (1 - 0.35 * sh)[..., None]
    img += r.normal(0, r.uniform(1, 6), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)

def make_sim(n, rand, seed):
    tw = Twin(); r = np.random.default_rng(seed)
    pool = T[conf & ~is_test, :2]          # T positions seen in training episodes (no test-episode information)
    X = np.zeros((n, H_IN, W_IN, 3), np.uint8); Y = np.zeros((n, 4), np.float32)
    for k in range(n):
        p = np.r_[pool[r.integers(len(pool))] + r.normal(0, 0.03, 2), r.uniform(-np.pi, np.pi)]
        a = r.uniform(0, 2 * np.pi); pu = p[:2] + r.uniform(0.09, 0.3) * np.array([np.cos(a), np.sin(a)])
        img = tw.render(p, pu if r.random() < 0.9 else None)
        X[k] = prep(randomise(img, r) if rand else img); Y[k] = label(p)
    return X, Y

def make_real(idx):
    return np.stack([prep(np.array(F[i])) for i in idx]), np.stack([label(T[i, :3]) for i in idx])

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(3, 24), blk(24, 48), blk(48, 64), blk(64, 96), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.h = nn.Sequential(nn.Linear(96, 128), nn.ReLU(), nn.Linear(128, 4))
    def forward(self, x): return self.h(self.f(x))

def to_t(X): return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0

def train(X, Y, epochs, seed=0, aug_fn=None):
    torch.manual_seed(seed); net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * (len(X) // 64); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    Xt, Yt = to_t(X), torch.from_numpy(Y); net.train()
    for e in range(epochs):
        perm = torch.randperm(len(X))
        for b in range(len(X) // 64):
            j = perm[b * 64:(b + 1) * 64]; loss = ((net(Xt[j]) - Yt[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()

@torch.no_grad()
def evaluate(net, X, Y):
    P = torch.cat([net(to_t(X[k:k + 256])) for k in range(0, len(X), 256)]).numpy()
    pos = np.hypot(*(P[:, :2] - Y[:, :2]).T) * SPAN * 100
    yaw = np.degrees(np.abs(wrap(np.arctan2(P[:, 3], P[:, 2]) - np.arctan2(Y[:, 3], Y[:, 2]))))
    return dict(pos_cm_median=round(float(np.median(pos)), 2), pos_cm_p90=round(float(np.percentile(pos, 90)), 2),
                yaw_deg_median=round(float(np.median(yaw)), 2), yaw_deg_p90=round(float(np.percentile(yaw, 90)), 2),
                within_2cm_5deg=round(float(np.mean((pos < 2) & (yaw < 5))), 3))

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 12000; EP = int(sys.argv[2]) if len(sys.argv) > 2 else 10; t0 = time.time()
    r = np.random.default_rng(1)
    test_clear = r.choice(np.where(conf & is_test)[0], 2000, replace=False)
    occl_pool = np.where(is_test & (T[:, 3] >= 0.9) & (vf >= 0.3) & (vf < 0.6))[0]; test_occl = r.choice(occl_pool, min(600, len(occl_pool)), replace=False)
    Xc, Yc = make_real(test_clear); Xo, Yo = make_real(test_occl)
    res = {'n_train_images': N, 'epochs': EP, 'test_real_frames_clear': len(test_clear), 'test_real_frames_partly_hidden': len(test_occl),
           'note': 'Labels are the camera tracker poses (static jitter p95 1.2 mm / 0.7 deg). Test frames come only from held-out episodes.'}
    for name, rand in [('twin_randomised', True), ('twin_plain', False)]:
        X, Y = make_sim(N, rand, seed=2); net = train(X, Y, EP)
        res[name] = {'real_clear': evaluate(net, Xc, Yc), 'real_partly_hidden': evaluate(net, Xo, Yo)}
        if name == 'twin_randomised': torch.save(net.state_dict(), f'{D}/pose_net_twin.pt')
        print(name, res[name], '%.0fs' % (time.time() - t0), flush=True)
    tr = r.choice(np.where(conf & ~is_test)[0], N, replace=N > (conf & ~is_test).sum())
    X, Y = make_real(tr); net = train(X, Y, EP)
    res['real_trained_reference'] = {'real_clear': evaluate(net, Xc, Yc), 'real_partly_hidden': evaluate(net, Xo, Yo)}
    print('real_trained_reference', res['real_trained_reference'], '%.0fs' % (time.time() - t0), flush=True)
    json.dump(res, open(f'{D}/sim2real_pose.json', 'w'), indent=1)
