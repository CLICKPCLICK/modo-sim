# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Clean background plate: per-pixel median over frames where that pixel shows neither the T nor the arm/rod."""
import os as _os, sys
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
sys.path.insert(0, str(_P(__file__).parent))
import warnings
import numpy as np, cv2
warnings.filterwarnings('ignore', 'All-NaN slice')
from tcommon import masks
F = np.load(f'{D}/frames.npy', mmap_mode='r')
idx = np.linspace(0, len(F) - 1, 700).astype(int)
stack = np.full((len(idx), 240, 320, 3), np.nan, np.float16)
for n, i in enumerate(idx):
    img = np.array(F[i]); red, occ = masks(img)
    bad = cv2.dilate(((red > 0) | (occ > 0)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    x = img.astype(np.float16); x[bad] = np.nan; stack[n] = x
plate = np.nanmedian(stack.astype(np.float32), axis=0)
med_all = np.median(F[idx], axis=0)
off_table = np.load(f'{D}/table_mask.npy') == 0
holes = np.isnan(plate[..., 0]) | off_table   # the wall and the robot base: plain median of all frames
plate[holes] = med_all[holes]
plate = plate.astype(np.uint8)
np.save(f'{D}/plate.npy', plate); cv2.imwrite(f'{D}/plate.png', cv2.cvtColor(plate, cv2.COLOR_RGB2BGR))
print('plate done; table pixels never seen clean:', int((np.isnan(plate[..., 0]) & ~off_table).sum()))
