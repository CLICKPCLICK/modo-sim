# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
import numpy as np, cv2
cam = np.load(f'{D}/camera.npz'); K, R, t = cam['K'], cam['R'], cam['t']
TM = np.load(f'{D}/table_mask.npy')
# Modo T (block frame, metres): bar centre (0,0.044) half (0.09,0.022); stem centre (0,-0.044) half (0.022,0.066)
BOXES = [((0.0, 0.044), (0.09, 0.022)), ((0.0, -0.044), (0.022, 0.066))]
def project(P):  # P (N,3) robot frame -> (N,2) pixels
    Xc = P @ R.T + t
    uv = Xc @ K.T
    return uv[:, :2] / uv[:, 2:3]
def corners(pose, s, h):
    x, y, th = pose; c, si = np.cos(th), np.sin(th)
    out = []
    for (bx, by), (hx, hy) in BOXES:
        pts = np.array([[bx - hx, by - hy], [bx + hx, by - hy], [bx + hx, by + hy], [bx - hx, by + hy]]) * s
        w = np.stack([x + c * pts[:, 0] - si * pts[:, 1], y + si * pts[:, 0] + c * pts[:, 1]], 1)
        out.append(np.concatenate([np.c_[w, np.zeros(4)], np.c_[w, np.full(4, h)]]))
    return out
def render(pose, s, h, shape=(240, 320), scale=1):
    m = np.zeros((shape[0] * scale, shape[1] * scale), np.uint8)
    for P in corners(pose, s, h):
        uv = project(P) * scale
        hull = cv2.convexHull(np.round(uv * 4).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=2)
    return m
def masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0].astype(int)
    red = (((hue < 8) | (hue > 170)) & (hsv[..., 1] > 90) & (hsv[..., 2] > 35)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    table = ((hsv[..., 2] > 140) & (hsv[..., 1] < 45)).astype(np.uint8)
    occ = ((red == 0) & (table == 0)).astype(np.uint8)   # arm, rod, shadow, outline: unknown
    occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))
    occ[red > 0] = 0
    return red, occ
def iou(rend, red, occ):
    valid = occ == 0
    inter = np.count_nonzero(rend & red)
    union = np.count_nonzero((rend | red) & valid)
    return inter / max(union, 1)
def plane_point(uv, z=0.0):  # back-project a pixel onto plane z
    ray = R.T @ np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0]); C = -R.T @ t
    lam = (z - C[2]) / ray[2]; return C + lam * ray
