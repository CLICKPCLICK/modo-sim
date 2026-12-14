# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
import numpy as np, pandas as pd, sys, json
sys.path.insert(0, str(_P(__file__).parent))
from replay import Sim, SCALE
from segments import ROD_R
from segments import T, S, wrap
def run(params, segs, H):
    sim = Sim(params); E = []
    for k in segs['k']:
        pred = sim.rollout(T[k, :3], S[k:k + H + 1])[-1]
        E.append([np.hypot(*(pred[:2] - T[k + H, :2])), abs(wrap(pred[2] - T[k + H, 2]))])
    return np.array(E)
def still(segs, H):
    return np.array([[np.hypot(*(T[k + H, :2] - T[k, :2])), abs(wrap(T[k + H, 2] - T[k, 2]))] for k in segs['k']])
def summ(E):
    return dict(pos_cm_median=round(float(np.median(E[:, 0]) * 100), 2), pos_cm_mean=round(float(E[:, 0].mean() * 100), 2),
                yaw_deg_median=round(float(np.degrees(np.median(E[:, 1]))), 2), yaw_deg_mean=round(float(np.degrees(E[:, 1].mean())), 2))
def full_report():
    fit = json.load(open(f'{D}/fit_result.json'))['params']
    rep = {}
    for H in (10, 30):
        sg = np.load(f'{D}/segs_H{H}.npy')
        for split, m in [('test_moving', sg[sg['moving'] & sg['test']]), ('test_all', sg[sg['test']]), ('train_moving', sg[sg['moving'] & ~sg['test']])]:
            r = {'n': int(len(m)), 'still': summ(still(m, H)), 'modo_default': summ(run({}, m, H)),
                 'modo_default_real_rod': summ(run({'radius': ROD_R / SCALE}, m, H)), 'fitted': summ(run(fit, m, H))}
            rep[f'H{H}_{split}'] = r; print(H, split, json.dumps(r), flush=True)
    json.dump(rep, open(f'{D}/stepa_report.json', 'w'), indent=1)


if __name__ == '__main__':
    full_report()
