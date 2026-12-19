# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Real Push-T track: how well does a world model predict a real T pushed by a real robot?

    MUJOCO_GL=egl python benchmarks/real_pusht_track.py --world-model path/to/wm.pt --track real_pusht_track.npz

The track file comes from ``scripts/real2sim/dynamics/export_track.py`` (the real Push-T dataset of Diffusion
Policy, 136 episodes, with the T tracked from the camera). For every held-out window in which the T moves, the
world model sees Modo renders of the real state at the window's start and receives the real pusher motion as
actions; its T after 1 s and 3 s is compared with the tracked real T. The same windows are scored for three
references stored in the track file: a T that never moves, Modo's default physics and Modo's physics fitted to
the training episodes. Any model behind ``world_model_api.py`` can be scored (not privileged models such as the
physics oracle, which need simulator states that do not exist for real data).
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world_model_api import load_world_model  # noqa: E402

from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Track:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.T, self.S, self.scale = z['T'].astype(np.float64), z['S'].astype(np.float64), float(z['scale'])
        self.z = z
        self.b = MujocoBackend()

    def render(self, px, py, tx, ty, yaw):
        b, d, q = self.b, self.b.data, self.b._qpos_idx
        mujoco.mj_resetData(b.model, d)
        d.qpos[q['pusher_x']], d.qpos[q['pusher_y']] = px, py
        d.qpos[q['t_x']], d.qpos[q['t_y']], d.qpos[q['t_yaw']] = tx, ty, yaw
        mujoco.mj_forward(b.model, d)
        return b.render_rgb(128, 128)

    def rollout(self, wm, k, H):
        """World-model prediction of the real T pose (x, y, yaw) H frames (10 Hz) after frame k."""
        T, S, sc = self.T, self.S, self.scale
        off = T[k, :2]

        def to_m(xy):
            return (np.asarray(xy) - off) / sc
        Pm = to_m(S[k - 1:k + H + 1])                                   # 10 Hz frames k-1 .. k+H
        path = np.concatenate([Pm[i] + (Pm[i + 1] - Pm[i]) * (np.arange(5)[:, None] / 5) for i in range(len(Pm) - 1)]
                              + [Pm[-1:]])                              # 50 Hz, Modo units
        K = wm.context
        ids = list(range(5 - K + 1, 6))
        frames = []
        for j in ids:
            w = j / 5.0
            txy = to_m(T[k - 1, :2]) * (1 - w) + to_m(T[k, :2]) * w
            yaw = T[k - 1, 2] + wrap(T[k, 2] - T[k - 1, 2]) * w
            frames.append(self.render(*path[j], *txy, yaw))
        acts = np.array([(path[j + 1] - path[j]) / 0.02 for j in ids[:-1]], np.float32).reshape(-1, 2)
        wm.reset(np.stack(frames), acts)
        pose = None
        for j in range(5, len(path) - 1):
            pose = wm.step(np.clip((path[j + 1] - path[j]) / 0.02, -1, 1).astype(np.float32))
        xy = np.asarray(pose[2:4]) * sc + off
        return np.array([xy[0], xy[1], np.arctan2(pose[5], pose[4])])

    def error(self, pred, k, H):
        return [float(np.hypot(*(pred[:2] - self.T[k + H, :2]))), float(abs(wrap(pred[2] - self.T[k + H, 2])))]


def summarise(E):
    E = np.asarray(E, np.float64)
    return {'n': int(len(E)), 'pos_cm_median': round(float(np.median(E[:, 0]) * 100), 2),
            'pos_cm_mean': round(float(E[:, 0].mean() * 100), 2),
            'yaw_deg_median': round(float(np.degrees(np.median(E[:, 1]))), 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--world-model', required=True, help="wm.pt checkpoint or package.module:Class")
    p.add_argument('--track', type=Path, required=True, help='real_pusht_track.npz from export_track.py')
    p.add_argument('--horizons', type=int, nargs='*', default=[10, 30], help='10 Hz frames: 10 = 1 s, 30 = 3 s')
    p.add_argument('--max-windows', type=int, default=0, help='Use only the first N windows per horizon (0: all).')
    p.add_argument('--out', type=Path, default=Path('real_pusht_track_result.json'))
    a = p.parse_args()
    tr = Track(a.track)
    wm = load_world_model(a.world_model)
    if getattr(wm, 'privileged', False):
        raise SystemExit('Privileged models (e.g. the physics oracle) need simulator states; real data has none.')
    out = {'world_model': wm.name, 'track': a.track.name}
    for H in a.horizons:
        ks = tr.z[f'k_H{H}']
        n = len(ks) if a.max_windows <= 0 else min(a.max_windows, len(ks))
        E = [tr.error(tr.rollout(wm, int(k), H), int(k), H) for k in ks[:n]]
        res = {'world_model': summarise(E)}
        for ref in ('still', 'default', 'fitted'):
            res[f'ref_{ref}'] = summarise(tr.z[f'{ref}_H{H}'][:n])
        out[f'{H / 10:g}s'] = res
        print(f'{H / 10:g} s:', json.dumps(res), flush=True)
    a.out.write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
