# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
import numpy as np, cv2, pandas as pd
F = np.load(f'{D}/frames.npy', mmap_mode='r')
tm = np.load(f'{D}/table_mask.npy')
tm = cv2.erode(tm, np.ones((5, 5), np.uint8)); tm[:, :14] = 0; tm[:, -6:] = 0
d = pd.read_parquet(f'{D}/data.parquet')
S = np.stack(d['observation.state'])[:, :2]
def tip(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    dark = ((hsv[..., 2] < 90) & (tm > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
    best = None
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < 25 or h < 8 or w > 14: continue          # rod: thin, tall
        if best is None or a > st[best][4]: best = k
    if best is None: return None
    ys, xs = np.nonzero(lab == best)
    yb = ys.max(); sel = ys >= yb - 2
    return np.array([xs[sel].mean(), yb + 0.5]), st[best]
out = np.full((len(F), 2), np.nan)
for i in range(0, len(F), 3):
    r = tip(F[i])
    if r is not None: out[i] = r[0]
np.save(f'{D}/tip_px.npy', out)
ok = ~np.isnan(out[:, 0]); print('detected', ok.sum(), 'of', len(range(0, len(F), 3)))

# Homography robot table plane (z = 0) -> image, from pusher-tip detections (RANSAC, 2 px).
import pandas as _pd
_S = np.stack(_pd.read_parquet(f'{D}/data.parquet')['observation.state'])[:, :2]
_ok = np.where(~np.isnan(out[:, 0]))[0]
Hm, inl = cv2.findHomography(_S[_ok].astype(np.float32), out[_ok].astype(np.float32), cv2.RANSAC, 2.0)
err = np.linalg.norm(cv2.perspectiveTransform(_S[_ok][None].astype(np.float32), Hm)[0] - out[_ok], axis=1)
np.save(f'{D}/H_robot2img.npy', Hm)
print('homography inliers %.3f, median reprojection error %.2f px' % (inl.mean(), np.median(err)))
