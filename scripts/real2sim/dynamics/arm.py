# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The robot arm in the image twin. The arm's image is set almost entirely by where the pusher tip is,
so the twin takes it from real frames of the training episodes: for a twin render with the tip at p,
the arm, rod and their shadow are cut out of the training frame whose tip was nearest to p and laid
over the render. Nothing comes from the test episodes."""
import os as _os, sys
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
sys.path.insert(0, str(_P(__file__).parent))
import numpy as np, cv2, pandas as pd
from tcommon import masks, render

F = np.load(f'{D}/frames.npy', mmap_mode='r'); T = np.load(f'{D}/t_track.npy')
TM = np.load(f'{D}/table_mask.npy') > 0
S_H = np.load(f'{D}/s_h.npy'); SC, HT = float(S_H[0]), float(S_H[1])
_d = pd.read_parquet(f'{D}/data.parquet'); S = np.stack(_d['observation.state'])[:, :2]; EP = _d.episode_index.values


def arm_mask(i):
    """Pixels of frame i covered by the arm, rod or their shadow (on or off the table)."""
    img = np.array(F[i]); red, occ = masks(img)
    t_rend = render(T[i, :3], SC, HT)
    k5 = np.ones((5, 5), np.uint8)
    edge = (cv2.dilate(t_rend, k5) - cv2.erode(t_rend, np.ones((3, 3), np.uint8))) > 0   # T outline band, not arm
    m = ((occ > 0) & ~edge & TM).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if st[k, 4] >= 40: keep[lab == k] = 1
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, k5)                 # close the gaps left by the edge band
    keep[~TM] = 1                                                       # off the table: take the real background with the arm in it
    return keep, img


class ArmLibrary:
    def __init__(self, train_mask, stride=3, cache=True):
        ok = train_mask & (T[:, 3] >= 0.9)
        self.idx = np.where(ok)[0][::stride]
        self.tip = S[self.idx]
        self.cache = {}
        if cache:                                   # masks and frames in RAM (one sequential pass over the file)
            for i in self.idx:
                m, img = arm_mask(i)
                self.cache[i] = (np.packbits(m), img)

    def nearest(self, p, rng=None, k=5):
        d = np.hypot(*(self.tip - np.asarray(p)[None]).T)
        cand = np.argpartition(d, k)[:k]
        j = cand[rng.integers(k)] if rng is not None else cand[np.argmin(d[cand])]
        return self.idx[j], float(d[j])

    def paste(self, img, p, rng=None):
        """Lay the arm for tip position p (robot frame, m) over a twin image."""
        j, dist = self.nearest(p, rng)
        if j in self.cache:
            pm, src = self.cache[j]; m = np.unpackbits(pm)[:src.shape[0] * src.shape[1]].reshape(src.shape[:2])
        else:
            m, src = arm_mask(j)
        out = img.copy(); out[m > 0] = src[m > 0]
        return out, j, dist
