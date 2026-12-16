# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Whole-episode test on real Push-T: does Modo predict how each real episode ends?

    python scripts/real2sim/dynamics/episode_outcomes.py [extra/wm.pt ...]

Needs the outputs of run_all.sh up to fit_physics.py. For every real episode the recorded pusher path is replayed
open loop from the T's first well-tracked pose, and the predicted final T is scored like the benchmark: coverage of
the goal outline. The goal is not recorded, so it is estimated as the median final pose of the episodes (the operators
stop once the T sits on the outline). Ranking agreement (Spearman) between real and predicted coverage across episodes
is the real-data version of the Fidelity Benchmark. Short windows are scored the same way: the last 3 s and 5 s of each
episode (MuJoCo), and the last 3 s while the pusher is still near the T (MuJoCo and world models, which need the
pusher inside their view).
"""
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
import numpy as np, sys, json
from scipy.stats import spearmanr
sys.path.insert(0, str(_P(__file__).parent))
from replay import Sim, SCALE
from segments import T, S, ep, conf, sdist, ROD_R, wrap, BOX

rng = np.random.default_rng(0)
EPS = np.unique(ep)
TEST = set(rng.choice(EPS, int(0.3 * len(EPS)), replace=False))   # same split as segments.py


def circ_median(a):
    m = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    return m + np.median(wrap(a - m))


# Points spread over the T footprint (block frame, real metres) for coverage.
_g = np.stack(np.meshgrid(np.linspace(-0.09, 0.09, 91), np.linspace(-0.11, 0.066, 89)), -1).reshape(-1, 2)
_in = np.zeros(len(_g), bool)
for (bx, by), (hx, hy) in BOX:
    _in |= (np.abs(_g[:, 0] - bx) <= hx) & (np.abs(_g[:, 1] - by) <= hy)
PTS = _g[_in] * SCALE


def inside(P, pose):
    x, y, th = pose; c, s = np.cos(th), np.sin(th)
    q = np.stack([c * (P[:, 0] - x) + s * (P[:, 1] - y), -s * (P[:, 0] - x) + c * (P[:, 1] - y)], 1) / SCALE
    m = np.zeros(len(P), bool)
    for (bx, by), (hx, hy) in BOX:
        m |= (np.abs(q[:, 0] - bx) <= hx + 1e-9) & (np.abs(q[:, 1] - by) <= hy + 1e-9)
    return m


def coverage(pose, goal):
    x, y, th = pose; c, s = np.cos(th), np.sin(th)
    W = np.stack([x + c * PTS[:, 0] - s * PTS[:, 1], y + s * PTS[:, 0] + c * PTS[:, 1]], 1)
    return float(inside(W, goal).mean())


def episode_bounds(e):
    idx = np.where(ep == e)[0]
    good = [k for k in idx if conf[k] and sdist(S[k], T[k, :3]) >= ROD_R - 0.003]
    return (good[0], good[-1]) if len(good) > 1 else None


def summarise(real, pred):
    real, pred = np.array(real), np.array(pred)
    rho = spearmanr(real, pred).statistic if len(real) > 2 else float('nan')
    boot = []
    for _ in range(1000):
        i = rng.integers(0, len(real), len(real))
        if len(np.unique(real[i])) > 2:
            boot.append(spearmanr(real[i], pred[i]).statistic)
    return dict(n=int(len(real)), spearman=round(float(rho), 3),
                spearman_ci95=[round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
                mean_abs_gap=round(float(np.abs(real - pred).mean()), 3), real_mean=round(float(real.mean()), 3),
                pred_mean=round(float(pred.mean()), 3),
                success_agreement_0p9=round(float(((real >= 0.9) == (pred >= 0.9)).mean()), 3))


def main():
    bounds = {e: episode_bounds(e) for e in EPS}
    bounds = {e: b for e, b in bounds.items() if b is not None}
    finals = np.array([T[b[1], :3] for b in bounds.values()])
    goal = np.array([np.median(finals[:, 0]), np.median(finals[:, 1]), circ_median(finals[:, 2])])
    spread = np.array([[np.hypot(*(f[:2] - goal[:2])), abs(wrap(f[2] - goal[2]))] for f in finals])
    print('goal', goal.round(4).tolist(), 'final-pose spread median %.1f cm %.1f deg' %
          (np.median(spread[:, 0]) * 100, np.degrees(np.median(spread[:, 1]))), flush=True)

    fit = json.load(open(f'{D}/fit_result.json'))['params']
    sims = {'mujoco_default_real_rod': Sim({'radius': ROD_R / SCALE}), 'mujoco_fitted': Sim(fit)}
    rows = []
    for e, (k0, kE) in bounds.items():
        r = dict(episode=int(e), test=bool(e in TEST), k0=int(k0), kE=int(kE), real_start=coverage(T[k0, :3], goal),
                 real_final=coverage(T[kE, :3], goal))
        for name, sim in sims.items():
            pred = sim.rollout(T[k0, :3], S[k0:kE + 1])[-1]
            r[name] = coverage(pred, goal)
            r[name + '_pos_err_cm'] = float(np.hypot(*(pred[:2] - T[kE, :2])) * 100)
        for W in (30, 50):                                   # last 3 s and 5 s
            k = kE - W
            if k >= k0 and conf[k] and sdist(S[k], T[k, :3]) >= ROD_R - 0.003:
                r[f'w{W}_real_start'] = coverage(T[k, :3], goal)
                for name, sim in sims.items():
                    r[f'w{W}_{name}'] = coverage(sim.rollout(T[k, :3], S[k:kE + 1])[-1], goal)
        rows.append(r)
        print(e, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)

    # 3 s windows that end on the last frame with the pusher still near the T (at the very end the arm moves
    # away, out of the world model's view): real vs predicted coverage at that frame, for MuJoCo and world models.
    from world_model_on_real import wm_rollout
    from world_model_api import ModoWorldModelV0
    near = lambda a, b: np.all(np.abs((S[a - 1:b + 1] - T[a, :2]) / SCALE) <= 0.30)
    for r in rows:
        for kC in range(r['kE'], r['k0'] + 31, -1):
            k = kC - 30
            if conf[kC] and conf[k] and sdist(S[k], T[k, :3]) >= ROD_R - 0.003 and near(k, kC):
                r['c30_k'] = int(kC); r['c30_real_end'] = coverage(T[kC, :3], goal); r['c30_real_start'] = coverage(T[k, :3], goal)
                for name, sim in sims.items():
                    r[f'c30_{name}'] = coverage(sim.rollout(T[k, :3], S[k:kC + 1])[-1], goal)
                break
    wms = [('wm_kit', f'{D}/wm_kit.pt')] + [(_P(x).parent.name, x) for x in sys.argv[1:]]
    for name, path in wms:
        wm = ModoWorldModelV0(path)
        for r in rows:
            if 'c30_k' in r:
                r[f'c30_{name}'] = coverage(wm_rollout(wm, r['c30_k'] - 30, 30), goal)
    print('windows near the T:', sum('c30_k' in r for r in rows), flush=True)

    out = dict(goal_pose=goal.tolist(), final_pose_spread_median_cm=round(float(np.median(spread[:, 0]) * 100), 2),
               final_pose_spread_median_deg=round(float(np.degrees(np.median(spread[:, 1]))), 2), n_episodes=len(rows))
    for split, sel in [('all', rows), ('test', [r for r in rows if r['test']])]:
        out[split] = {}
        out[split]['still (start pose kept)'] = summarise([r['real_final'] for r in sel], [r['real_start'] for r in sel])
        for name in sims:
            out[split]['episode_' + name] = summarise([r['real_final'] for r in sel], [r[name] for r in sel])
            out[split]['episode_' + name]['final_pos_err_cm_median'] = round(float(np.median([r[name + '_pos_err_cm'] for r in sel])), 2)
        for W in (30, 50):
            ws = [r for r in sel if f'w{W}_real_start' in r]
            out[split][f'last{W // 10}s_still'] = summarise([r['real_final'] for r in ws], [r[f'w{W}_real_start'] for r in ws])
            for name in sims:
                out[split][f'last{W // 10}s_{name}'] = summarise([r['real_final'] for r in ws], [r[f'w{W}_{name}'] for r in ws])
        cs = [r for r in sel if 'c30_k' in r]
        if len(cs) > 2:
            for name in ['real_start'] + list(sims) + [n for n, _ in wms]:
                out[split][f'near3s_{name}'] = summarise([r['c30_real_end'] for r in cs], [r[f'c30_{name}'] for r in cs])
        for name in sims:
            e = [r[name + '_pos_err_cm'] for r in sel]
            out[split]['episode_' + name]['final_pos_err_within_2cm'] = round(float(np.mean(np.array(e) < 2)), 3)
    print(json.dumps(out, indent=1))
    json.dump(dict(summary=out, episodes=rows), open(f'{D}/episode_outcomes.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
