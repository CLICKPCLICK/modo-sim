# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
import numpy as np, cv2, sys, pandas as pd
sys.path.insert(0, str(_P(__file__).parent))
from tcommon import *
from scipy.optimize import minimize
F=np.load(f'{D}/frames.npy',mmap_mode='r')
d=pd.read_parquet(f'{D}/data.parquet'); S=np.stack(d['observation.state'])[:,:2]; Hm=np.load(f'{D}/H_robot2img.npy')
tips=cv2.perspectiveTransform(S[None].astype(np.float32),Hm)[0]
rng=np.random.default_rng(0); clean=[]
for i in rng.permutation(len(F)):
    red,occ=masks(np.array(F[i]))
    if red.sum()<400: continue
    ys,xs=np.nonzero(red)
    if np.min(np.hypot(xs-tips[i,0],ys-tips[i,1]))>45 and xs.min()>20 and xs.max()<300: clean.append(i)
    if len(clean)>=40: break
np.save(f'{D}/clean_idx.npy',np.array(clean)); print('clean',len(clean))
def fit_frame(i,s,h):
    red,occ=masks(np.array(F[i])); ys,xs=np.nonzero(red)
    c=plane_point((xs.mean(),ys.mean()),h)
    best=None
    for th0 in np.linspace(-np.pi,np.pi,36,endpoint=False):
        x0=np.array([c[0],c[1],th0]); v=-iou(render(x0,s,h),red,occ)
        if best is None or v<best[0]: best=(v,x0)
    sim=best[1]+np.array([[0,0,0],[0.01,0,0],[0,0.01,0],[0,0,0.1]])
    r=minimize(lambda p:-iou(render(p,s,h),red,occ),best[1],method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-5,initial_simplex=sim))
    return -r.fun, r.x
if __name__=='__main__':
    def J(p):
        sc, hh = p; return -np.mean([fit_frame(i, sc, hh)[0] for i in clean[:40]])
    r = minimize(J, [0.9, 0.03], method='Nelder-Mead', options=dict(initial_simplex=[[0.9, 0.03], [0.92, 0.03], [0.9, 0.034]], xatol=1e-3, fatol=1e-4, maxiter=40))
    print('T scale (real / Modo) %.4f, height %.4f m, mean IoU %.4f' % (r.x[0], r.x[1], -r.fun))
    np.save(f'{D}/s_h.npy', r.x)
