# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Download the real Push-T dataset (Columbia, Diffusion Policy; LeRobot copy) and decode the fixed camera.

    MODO_REAL_DIR=runs/real_pusht_lerobot python scripts/real2sim/dynamics/fetch_and_decode.py

Writes data.parquet (pusher x, y in the robot frame at 10 Hz), episodes.parquet, main.mp4, frames.npy
(uint8, 27808 x 240 x 320 x 3, about 6.4 GB), table_mask.npy and the reference World Model v0 (wm_kit.pt).
"""
import os, subprocess
from pathlib import Path
import numpy as np, cv2
from huggingface_hub import hf_hub_download

D = Path(os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')); D.mkdir(parents=True, exist_ok=True)
REPO = 'lerobot/columbia_cairlab_pusht_real'
for f, name in [('data/chunk-000/file-000.parquet', 'data.parquet'), ('meta/episodes/chunk-000/file-000.parquet', 'episodes.parquet'),
                ('videos/observation.images.image/chunk-000/file-000.mp4', 'main.mp4')]:
    p = hf_hub_download(REPO, f, repo_type='dataset'); (D / name).unlink(missing_ok=True); (D / name).symlink_to(p)
wm = hf_hub_download('clickpclick/modo-fidelity-kit', 'world_model/wm.pt'); (D / 'wm_kit.pt').unlink(missing_ok=True); (D / 'wm_kit.pt').symlink_to(wm)

N, H, W = 27808, 240, 320
mm = np.lib.format.open_memmap(D / 'frames.npy', mode='w+', dtype=np.uint8, shape=(N, H, W, 3))
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', str(D / 'main.mp4'), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE, bufsize=10**8)
i = 0
while i < N:
    b = p.stdout.read(H * W * 3)
    if len(b) < H * W * 3: break
    mm[i] = np.frombuffer(b, np.uint8).reshape(H, W, 3); i += 1
mm.flush(); print('frames', i)

# Table mask: the largest bright, unsaturated region of the median frame, filled to its convex hull.
idx = np.linspace(0, i - 1, 600).astype(int)
med = np.median(mm[idx], axis=0).astype(np.uint8)
hsv = cv2.cvtColor(med, cv2.COLOR_RGB2HSV)
table = ((hsv[..., 2] > 150) & (hsv[..., 1] < 40)).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(table)
tm = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
th = np.zeros_like(tm); cv2.fillConvexPoly(th, cv2.convexHull(cv2.findNonZero(tm)), 1)
np.save(D / 'table_mask.npy', th)
