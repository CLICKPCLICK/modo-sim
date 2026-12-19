# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Bundle the real Push-T pipeline output into one small file for the real-data track.

    python scripts/real2sim/dynamics/export_track.py   # after run_all.sh steps 1-8 (MODO_REAL_DIR)

Writes ``$MODO_REAL_DIR/real_pusht_track.npz``: the tracked T and the recorded pusher for every frame, the
held-out 1 s and 3 s test windows, and the per-window errors of three references (a T that never moves,
Modo's default physics and the fitted physics). ``benchmarks/real_pusht_track.py`` scores any world model on
it without rerunning the pipeline.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from replay import SCALE, Sim  # noqa: E402
from segments import ROD_R, S, T, ep, vf  # noqa: E402
from world_model_on_real import D, err  # noqa: E402


def windows(H):
    sg = np.load(f'{D}/segs_H{H}.npy')
    m = sg[sg['moving'] & sg['test']]
    m = m[m['k'] > 0]
    keep = [np.all(np.abs((S[k - 1:k + H + 1] - T[k, :2]) / SCALE) <= 0.30) for k in m['k']]
    return m[np.array(keep, bool)]['k']


def main():
    fit = json.load(open(f'{D}/fit_result.json'))['params']
    out = dict(T=T.astype(np.float32), S=S.astype(np.float32), ep=ep.astype(np.int32), vis_frac=vf.astype(np.float32),
               scale=np.float64(SCALE), rod_r=np.float64(ROD_R), fit_params=json.dumps(fit))
    for H in (10, 30):
        ks = windows(H)
        out[f'k_H{H}'] = ks.astype(np.int32)
        out[f'still_H{H}'] = np.array([err(T[k, :3], k, H) for k in ks], np.float32)
        for name, p in [('default', {}), ('fitted', fit)]:
            sim = Sim(p)
            out[f'{name}_H{H}'] = np.array([err(sim.rollout(T[k, :3], S[k:k + H + 1])[-1], k, H) for k in ks], np.float32)
        print(H, 'windows', len(ks), {n: round(float(np.median(out[f'{n}_H{H}'][:, 0]) * 100), 2)
                                      for n in ('still', 'default', 'fitted')}, flush=True)
    np.savez_compressed(f'{D}/real_pusht_track.npz', **out)
    print('wrote', f'{D}/real_pusht_track.npz')


if __name__ == '__main__':
    main()
