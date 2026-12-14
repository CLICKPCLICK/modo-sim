# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
import numpy as np, pandas as pd, sys, json
sys.path.insert(0, str(_P(__file__).parent))
from replay import SCALE
T = np.load(f'{D}/t_track.npy'); vf = np.load(f'{D}/vis_frac.npy')
d = pd.read_parquet(f'{D}/data.parquet'); S = np.stack(d['observation.state'])[:, :2].astype(np.float64); ep = d.episode_index.values
ROD_R = json.load(open(f'{D}/rod.json'))['rod_diameter_m'] / 2
conf = (T[:, 3] >= 0.95) & (vf >= 0.6)
BOX = [((0.0, 0.044), (0.09, 0.022)), ((0.0, -0.044), (0.022, 0.066))]
def sdist(p, pose):   # signed distance (m) from point p to the real T footprint
    x, y, th = pose; c, s = np.cos(th), np.sin(th)
    q = np.array([c * (p[0] - x) + s * (p[1] - y), -s * (p[0] - x) + c * (p[1] - y)]) / SCALE
    ds = []
    for (bx, by), (hx, hy) in BOX:
        dd = np.abs(q - [bx, by]) - [hx, hy]
        ds.append(np.linalg.norm(np.maximum(dd, 0)) + min(max(dd[0], dd[1]), 0))
    return min(ds) * SCALE
def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi
def make(H, stride=5, seed=0):
    rng = np.random.default_rng(seed); eps = np.unique(ep); test_eps = set(rng.choice(eps, int(0.3 * len(eps)), replace=False))
    segs = []
    for k in range(0, len(T) - H, stride):
        if ep[k] != ep[k + H] or not (conf[k] and conf[k + H]): continue
        if sdist(S[k], T[k, :3]) < ROD_R - 0.003: continue          # pusher starts inside the tracked T: bad state
        dp = np.hypot(*(T[k + H, :2] - T[k, :2])); dth = abs(wrap(T[k + H, 2] - T[k, 2]))
        segs.append((k, ep[k] in test_eps, dp > 0.01 or dth > np.radians(5), dp, dth))
    return np.array(segs, dtype=[('k', int), ('test', bool), ('moving', bool), ('dp', float), ('dth', float)])
if __name__ == '__main__':
    for H in (10, 30):
        sg = make(H); np.save(f'{D}/segs_H{H}.npy', sg)
        print(H, 'segments', len(sg), 'moving', sg['moving'].sum(), 'test moving', (sg['moving'] & sg['test']).sum(),
              'median true move (moving): %.1f cm %.1f deg' % (np.median(sg['dp'][sg['moving']]) * 100, np.degrees(np.median(sg['dth'][sg['moving']]))))
