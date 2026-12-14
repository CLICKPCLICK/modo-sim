# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
import numpy as np, sys, json, time
sys.path.insert(0, str(_P(__file__).parent))
from evaluate import run, still, summ
from replay import SCALE, DEFAULT
from segments import ROD_R
from scipy.optimize import minimize
H = 10
sg = np.load(f'{D}/segs_H{H}.npy'); tr = sg[sg['moving'] & ~sg['test']]
rng = np.random.default_rng(0); tr = tr[rng.choice(len(tr), min(500, len(tr)), replace=False)]
base = still(tr, H).mean(0)
NAMES = ['fl_xy', 'damp_xy', 'fl_yaw', 'damp_yaw', 'mu']
x0 = np.log([DEFAULT[n] for n in NAMES])
R = ROD_R / SCALE
def params(x):
    p = dict(zip(NAMES, np.exp(x))); p['mu_p'] = p['mu']; p['radius'] = R; return p
log = []
def J(x):
    E = run(params(x), tr, H).mean(0); v = float(E[0] / base[0] + E[1] / base[1])
    log.append((v, x.tolist())); print(len(log), round(v, 4), np.exp(x).round(4).tolist(), flush=True); return v
t = time.time()
sim0 = np.eye(5) * 0.7 + x0; sim0 = np.vstack([x0, sim0])
r = minimize(J, x0, method='Nelder-Mead', options=dict(initial_simplex=sim0, maxfev=160, xatol=1e-3, fatol=1e-4))
best = params(r.x); json.dump(dict(params=best, J=r.fun, J_default=log[0][0], evals=len(log), seconds=time.time() - t), open(f'{D}/fit_result.json', 'w'), indent=1)
print('done', best, r.fun)
