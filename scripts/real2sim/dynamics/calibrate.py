# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
# Full pinhole camera (f, R, t) from the table-plane homography (robot frame, z=0 plane).
import numpy as np
from scipy.optimize import minimize_scalar
H = np.load(f'{D}/H_robot2img.npy'); cx, cy = 160.0, 120.0
def decomp(f):
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
    M = np.linalg.inv(K) @ H
    s = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    M = M * s
    if M[2, 2] < 0: M = -M
    r1, r2, t = M[:, 0], M[:, 1], M[:, 2]
    return K, r1, r2, t
def cost(f):
    _, r1, r2, _ = decomp(f)
    return (r1 @ r2 / (np.linalg.norm(r1) * np.linalg.norm(r2))) ** 2 + (np.linalg.norm(r1) / np.linalg.norm(r2) - 1) ** 2
res = minimize_scalar(cost, bounds=(100, 2000), method='bounded'); f = res.x
K, r1, r2, t = decomp(f)
r1 /= np.linalg.norm(r1); r2 -= r1 * (r1 @ r2); r2 /= np.linalg.norm(r2); r3 = np.cross(r1, r2)
R = np.stack([r1, r2, r3], 1)
C = -R.T @ t
print('f', round(f, 1), 'cost', res.fun, 'camera centre (robot frame, m)', C.round(3))
np.savez(f'{D}/camera.npz', K=K, R=R, t=t, f=f)
# z axis: does +z point up (camera above table => C_z > 0)?
