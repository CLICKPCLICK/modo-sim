# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
import numpy as np, sys, pandas as pd
sys.path.insert(0, str(_P(__file__).parent))
from tcommon import *
from scipy.optimize import minimize
from multiprocessing import Pool
F = np.load(f'{D}/frames.npy', mmap_mode='r')
d = pd.read_parquet(f'{D}/data.parquet'); ep = d.episode_index.values
s, h = np.load(f'{D}/s_h.npy')
def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi
def refine(x0, red, occ, step=(0.008, 0.008, 0.08)):
    sim = x0 + np.array([[0, 0, 0], [step[0], 0, 0], [0, step[1], 0], [0, 0, step[2]]])
    r = minimize(lambda p: -iou(render(p, s, h), red, occ), x0, method='Nelder-Mead',
                 options=dict(xatol=1e-4, fatol=1e-5, initial_simplex=sim, maxfev=250))
    return r.x, -r.fun
def global_init(red, occ):
    ys, xs = np.nonzero(red); c = plane_point((xs.mean(), ys.mean()), h)
    best = None
    for th0 in np.linspace(-np.pi, np.pi, 36, endpoint=False):
        x0 = np.array([c[0], c[1], th0]); v = iou(render(x0, s, h), red, occ)
        if best is None or v > best[0]: best = (v, x0)
    return refine(best[1], red, occ, (0.01, 0.01, 0.1))
def track_episode(e):
    idx = np.where(ep == e)[0]
    out = np.full((len(idx), 5), np.nan)  # x, y, yaw, iou, visible_red_px
    prev = None
    for k, i in enumerate(idx):
        red, occ = masks(np.array(F[i])); nred = int(red.sum())
        if nred < 60:
            out[k, 4] = nred; continue
        if prev is None:
            x, v = global_init(red, occ)
        else:
            x, v = refine(prev, red, occ)
            if v < 0.85:
                x2, v2 = global_init(red, occ)
                if v2 > v + 0.03: x, v = x2, v2
        x[2] = wrap(x[2]); prev = x
        out[k] = [x[0], x[1], x[2], v, nred]
    return e, idx, out
if __name__ == '__main__':
    eps = np.unique(ep)
    if len(sys.argv) > 1: eps = eps[:int(sys.argv[1])]
    res = np.full((len(F), 5), np.nan)
    with Pool(min(4, _os.cpu_count() or 2)) as p:
        for e, idx, out in p.imap_unordered(track_episode, eps):
            res[idx] = out; print(e, end=' ', flush=True)
    np.save(f'{D}/t_track.npy', res); print()
    ok = ~np.isnan(res[:, 3]); print('tracked', ok.sum(), 'iou median', np.nanmedian(res[:, 3]).round(4), 'p10', np.nanpercentile(res[:, 3], 10).round(4))
