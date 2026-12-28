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

The windows come from a fixed list of 40 held-out episodes stored with its SHA-256 in
``benchmarks/splits/real_pusht_heldout.json``; the script refuses a track file whose windows lie outside it. The
result (``--out``) has a ``summary`` with the median errors of the world model and the references per horizon
and 95% intervals that resample held-out episodes, a ``leaderboard`` row (1 s and 3 s T error next to the three
references) and a ``windows`` array with one row per scored window (``modo_sim.real.pusht_track``).

Every episode of the track file first passes the real-data quality checks of ``modo_sim.real.quality`` (non-finite
values, pose jumps between confident frames, tracking dropouts). ``--quality report`` (default) records the
flagged episodes in ``summary.quality`` and scores every window; ``--quality exclude`` also leaves out the windows
of flagged episodes and records which and why; ``--quality off`` skips the checks.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world_model_api import load_world_model  # noqa: E402

from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402
from modo_sim.real import pusht_track as pt  # noqa: E402
from modo_sim.real import quality as rq  # noqa: E402
from modo_sim.real.records import from_track  # noqa: E402

HELDOUT = Path(__file__).resolve().parent / "splits" / "real_pusht_heldout.json"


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


summarise = pt.summarise


def track_quality(z, mode):
    """Quality report of the track file's episodes and the dataset episodes to leave out (issue #490)."""
    if mode == 'off':
        return None, set()
    eps = from_track(z)
    T = np.asarray(z['T'])
    valid = None
    if T.shape[1] >= 4 and 'vis_frac' in z:
        conf = rq.track_confidence(T, z['vis_frac'])
        valid = {e.episode_id: conf[e.metadata['first_frame']:e.metadata['first_frame'] + e.metadata['frames']]
                 for e in eps}
    reports = rq.check_episodes(eps, pose='t_track', valid=valid, rate_hz=10.0)
    flagged = {e.metadata['dataset_episode'] for e, r in zip(eps, reports) if not r.ok}
    q = {'mode': mode, 'checks': list(rq.CHECKS), 'limits': dict(vars(rq.Limits())),
         **rq.summary(reports)}
    excluded = flagged if mode == 'exclude' else set()
    q['excluded_dataset_episodes'] = sorted(int(e) for e in excluded)
    print(f"quality: {q['flagged']} of {q['episodes']} episodes flagged"
          + (f", {len(excluded)} left out" if excluded else ''), flush=True)
    return q, excluded


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--world-model', required=True, help="wm.pt checkpoint or package.module:Class")
    p.add_argument('--track', type=Path, required=True, help='real_pusht_track.npz from export_track.py')
    p.add_argument('--horizons', type=int, nargs='*', default=[10, 30], help='10 Hz frames: 10 = 1 s, 30 = 3 s')
    p.add_argument('--max-windows', type=int, default=0, help='Use only the first N windows per horizon (0: all).')
    p.add_argument('--heldout', type=Path, default=HELDOUT, help='held-out episode list (default: the stored one)')
    p.add_argument('--n-boot', type=int, default=1000, help='bootstrap resamples of held-out episodes')
    p.add_argument('--quality', choices=('report', 'exclude', 'off'), default='report',
                   help='data-quality checks: record flagged episodes (report), also drop their windows (exclude)')
    p.add_argument('--out', type=Path, default=Path('real_pusht_track_result.json'))
    a = p.parse_args()
    heldout = pt.load_heldout(a.heldout)
    tr = Track(a.track)
    if 'ep' not in tr.z:
        raise SystemExit(f'{a.track} has no per-frame episode array "ep"; rebuild it with export_track.py')
    episodes = pt.check_windows(tr.z['ep'], {H: tr.z[f'k_H{H}'] for H in a.horizons}, heldout['episodes'])
    quality, excluded = track_quality(tr.z, a.quality)
    wm = load_world_model(a.world_model)
    if getattr(wm, 'privileged', False):
        raise SystemExit('Privileged models (e.g. the physics oracle) need simulator states; real data has none.')
    per_horizon = {}
    for H in a.horizons:
        keep = ~np.isin(episodes[H], sorted(excluded))
        ks = tr.z[f'k_H{H}'][keep]
        n = len(ks) if a.max_windows <= 0 else min(a.max_windows, len(ks))
        E = np.array([tr.error(tr.rollout(wm, int(k), H), int(k), H) for k in ks[:n]], np.float64).reshape(-1, 2)
        per_horizon[H] = {'k': ks[:n], 'episodes': episodes[H][keep][:n], 'world_model': E,
                          **{r: tr.z[f'{r}_H{H}'][keep][:n] for r in pt.REFERENCES}}
        print(f'{H / 10:g} s:', json.dumps({'world_model': summarise(E),
                                            **{f'ref_{r}': summarise(per_horizon[H][r]) for r in pt.REFERENCES}}),
              flush=True)
    out = pt.build_result(wm.name, a.track.name, hashlib.sha256(a.track.read_bytes()).hexdigest(), heldout,
                          per_horizon, n_boot=a.n_boot, max_windows=a.max_windows, quality=quality)
    problems = pt.validate(out)
    if problems:
        raise SystemExit('result failed its own checks: ' + '; '.join(problems))
    a.out.write_text(json.dumps(out, indent=2))
    print('leaderboard:', json.dumps(out['leaderboard']), flush=True)


if __name__ == '__main__':
    main()
