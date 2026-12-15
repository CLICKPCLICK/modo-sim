# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""How close is the image twin to the real camera? Compared on well-tracked frames, ignoring the arm."""
import os as _os, sys, json
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
sys.path.insert(0, str(_P(__file__).parent))
import numpy as np, pandas as pd
from twin import Twin
from tcommon import masks
F = np.load(f'{D}/frames.npy', mmap_mode='r'); T = np.load(f'{D}/t_track.npy'); vf = np.load(f'{D}/vis_frac.npy')
S = np.stack(pd.read_parquet(f'{D}/data.parquet')['observation.state'])[:, :2]
TM = np.load(f'{D}/table_mask.npy') > 0
tw = Twin(); rng = np.random.default_rng(0)
good = rng.choice(np.where((T[:, 3] >= 0.95) & (vf >= 0.6))[0], 1000, replace=False)
ious, mae, mae_plate, psnr = [], [], [], []
for i in good:
    real = np.array(F[i]); sim = tw.render(T[i, :3], S[i])
    rr, occ = masks(real); rs, _ = masks(sim)
    valid = TM & (occ == 0)
    ious.append(np.count_nonzero(rr & rs & valid) / max(np.count_nonzero((rr | rs) & valid), 1))
    d = np.abs(real.astype(np.float32) - sim.astype(np.float32))[valid]
    mae.append(d.mean()); psnr.append(10 * np.log10(255 ** 2 / max((d ** 2).mean(), 1e-6)))
    mae_plate.append(np.abs(real.astype(np.float32) - tw.plate.astype(np.float32))[valid].mean())
out = dict(frames=len(good), red_mask_iou_median=round(float(np.median(ious)), 4), red_mask_iou_p10=round(float(np.percentile(ious, 10)), 4),
           pixel_mae_table_median=round(float(np.median(mae)), 2), psnr_table_median_db=round(float(np.median(psnr)), 2),
           pixel_mae_empty_table_median=round(float(np.median(mae_plate)), 2),
           note='Pixels hidden by the arm in the real frame and pixels off the table are excluded. "empty table" = plate alone, for reference.')
json.dump(out, open(f'{D}/twin_gap.json', 'w'), indent=1); print(out)
