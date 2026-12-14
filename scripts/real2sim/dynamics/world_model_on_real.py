# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World Model v0 vs MuJoCo on real Push-T segments (run with MUJOCO_GL=egl on headless machines).

    python scripts/real2sim/dynamics/world_model_on_real.py 10 [extra/wm.pt ...]

Each segment is mapped into Modo units with its own offset (the T's start position -> Modo origin), so the
world model sees in-distribution renders; MuJoCo without rails is translation invariant, so this changes nothing for it."""
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
import numpy as np, sys, json, mujoco
sys.path.insert(0, str(_P(__file__).parent)); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'benchmarks'))
from replay import Sim, SCALE
from segments import T, S, wrap
from world_model_api import ModoWorldModelV0
from modo_sim.physics.mujoco_backend import MujocoBackend
B = MujocoBackend()
q = B._qpos_idx
def render(px, py, tx, ty, yaw):
    d = B.data; mujoco.mj_resetData(B.model, d)
    d.qpos[q['pusher_x']], d.qpos[q['pusher_y']], d.qpos[q['t_x']], d.qpos[q['t_y']], d.qpos[q['t_yaw']] = px, py, tx, ty, yaw
    mujoco.mj_forward(B.model, d); return B.render_rgb(128, 128)
def interp_angle(a, b, w): return a + wrap(b - a) * w
def wm_rollout(wm, k, H):
    off = T[k, :2]
    to_m = lambda xy: (np.asarray(xy) - off) / SCALE
    # 50 Hz pusher path in Modo units
    Pm = to_m(S[k - 1:k + H + 1])                               # frames k-1 .. k+H
    path = np.concatenate([Pm[i] + (Pm[i + 1] - Pm[i]) * (np.arange(5)[:, None] / 5) for i in range(len(Pm) - 1)] + [Pm[-1:]])
    # context: the last K Modo steps up to frame k (path indices 5-K+1 .. 5), T interpolated between frames k-1 and k
    K = wm.context; ids = list(range(5 - K + 1, 6)); frames = []
    for j in ids:
        w = j / 5.0
        Txy = to_m(T[k - 1, :2]) * (1 - w) + to_m(T[k, :2]) * w; yaw = interp_angle(T[k - 1, 2], T[k, 2], w)
        frames.append(render(*path[j], *Txy, yaw))
    acts = [(path[j + 1] - path[j]) / 0.02 for j in ids[:-1]]
    wm.reset(np.stack(frames), acts)
    pose = None
    for j in range(5, len(path) - 1):
        pose = wm.step(np.clip((path[j + 1] - path[j]) / 0.02, -1, 1))
    xy = pose[2:4] * SCALE + off; yaw = np.arctan2(pose[5], pose[4])
    return np.array([xy[0], xy[1], yaw])
def err(pred, k, H): return [np.hypot(*(pred[:2] - T[k + H, :2])), abs(wrap(pred[2] - T[k + H, 2]))]
if __name__ == '__main__':
    H = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    sg = np.load(f'{D}/segs_H{H}.npy'); m = sg[sg['moving'] & sg['test']]
    m = m[[k > 0 and k - 1 >= 0 for k in m['k']]]
    # keep segments whose pusher stays in the camera view of Modo (|x|,|y| <= 0.3 m in Modo units around the T start)
    keep = [np.all(np.abs((S[k - 1:k + H + 1] - T[k, :2]) / SCALE) <= 0.30) for k in m['k']]
    m = m[np.array(keep)]
    fit = json.load(open(f'{D}/fit_result.json'))['params']
    res = {}
    res['still'] = [err(T[k, :3], k, H) for k in m['k']]
    for name, p in [('mujoco_default_r2.2', {}), ('mujoco_fitted', fit)]:
        sim = Sim(p); res[name] = [err(sim.rollout(T[k, :3], S[k:k + H + 1])[-1], k, H) for k in m['k']]
    models = [('wm_kit', f'{D}/wm_kit.pt')] + [(_P(x).parent.name, x) for x in sys.argv[2:]]   # extra checkpoints: argv[2:]
    for name, path in models:
        wm = ModoWorldModelV0(path); res[name] = [err(wm_rollout(wm, k, H), k, H) for k in m['k']]
    out = {'H_frames_10Hz': H, 'n_segments': len(m)}
    for kname, E in res.items():
        E = np.array(E); out[kname] = dict(pos_cm_median=round(float(np.median(E[:, 0]) * 100), 2), pos_cm_mean=round(float(E[:, 0].mean() * 100), 2),
                                           yaw_deg_median=round(float(np.degrees(np.median(E[:, 1]))), 2), yaw_deg_mean=round(float(np.degrees(E[:, 1].mean())), 2))
        print(kname, out[kname], flush=True)
    np.save(f'{D}/stepb_errors_H{H}.npy', {k: np.array(v) for k, v in res.items()}, allow_pickle=True)
    json.dump(out, open(f'{D}/stepb_H{H}.json', 'w'), indent=1)
