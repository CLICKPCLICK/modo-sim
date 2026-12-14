# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Rod (pusher) diameter from its image width near the tip, and the visible fraction of each tracked T."""
import os as _os, sys, json
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
sys.path.insert(0, str(_P(__file__).parent))
import numpy as np, cv2, pandas as pd
from tcommon import K, R, t, render
F = np.load(f'{D}/frames.npy', mmap_mode='r'); P = np.load(f'{D}/tip_px.npy'); T = np.load(f'{D}/t_track.npy'); s, h = np.load(f'{D}/s_h.npy')
S = np.stack(pd.read_parquet(f'{D}/data.parquet')['observation.state'])[:, :2]
W = []
for i in np.where(~np.isnan(P[:, 0]))[0][::4]:
    dark = cv2.cvtColor(np.array(F[i]), cv2.COLOR_RGB2HSV)[..., 2] < 90
    u, v = P[i]; v = int(v); ws = []
    for r in range(v - 9, v - 3):
        row = dark[r, int(u) - 12:int(u) + 13]
        if row.sum(): xs = np.nonzero(row)[0]; ws.append(xs.max() - xs.min() + 1)
    if len(ws) >= 4:
        Z = (R @ np.array([S[i, 0], S[i, 1], 0.01]) + t)[2]; W.append(np.median(ws) * Z / K[0, 0])
dia = float(np.median(W)); json.dump({'rod_diameter_m': dia, 'n': len(W)}, open(f'{D}/rod.json', 'w'))
area = np.array([render(T[i, :3], s, h).sum() if not np.isnan(T[i, 0]) else np.nan for i in range(len(T))])
np.save(f'{D}/vis_frac.npy', T[:, 4] / area)
print('rod diameter %.4f m (n=%d)' % (dia, len(W)))
