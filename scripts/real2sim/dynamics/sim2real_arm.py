# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Sim-to-real pose test, round 2: the arm in the twin, and twin v2.
Same network, training size, test frames and labels as sim2real_pose.py; only the training images change:
  twin_randomised_arm   twin v1 + randomisation, and in 70% of images the real arm (from a training-episode
                        frame with the nearest pusher tip, arm.py) laid over the render instead of synthetic blobs
  twin2_randomised_arm  the same on twin v2 (refined camera, view-dependent colour, soft edges, contact shadow)

    python scripts/real2sim/dynamics/sim2real_arm.py [n_train_images] [epochs] [variant ...]   -> sim2real_arm.json
(run one variant per process if memory is short; results are merged into the same JSON)
"""
import os as _os, sys, json, time
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
sys.path.insert(0, str(_P(__file__).parent))
import numpy as np, torch
import sim2real_pose as sp
from sim2real_pose import T, conf, is_test, vf, prep, label, train, evaluate, make_real, H_IN, W_IN
from arm import ArmLibrary


def randomise(img, r, blobs):
    """sim2real_pose.randomise, optionally without its synthetic occluder blobs."""
    if blobs:
        return sp.randomise(img, r)
    state = r.bit_generator.state
    rr = np.random.default_rng(); rr.bit_generator.state = state
    orig = rr.integers
    class _R:                                         # same draws, but zero occluders
        def __getattr__(s, k): return getattr(rr, k)
        def integers(s, lo, hi=None, *a, **kw): return 0 if (lo, hi) == (0, 3) else orig(lo, hi, *a, **kw)
    out = sp.randomise(img, _R())
    r.bit_generator.state = rr.bit_generator.state
    return out


def make_sim(n, twin, lib, seed, p_arm=0.7):
    r = np.random.default_rng(seed)
    pool = T[conf & ~is_test, :2]
    X = np.zeros((n, H_IN, W_IN, 3), np.uint8); Y = np.zeros((n, 4), np.float32); n_arm = 0
    for k in range(n):
        p = np.r_[pool[r.integers(len(pool))] + r.normal(0, 0.03, 2), r.uniform(-np.pi, np.pi)]
        a = r.uniform(0, 2 * np.pi); pu = p[:2] + r.uniform(0.09, 0.3) * np.array([np.cos(a), np.sin(a)])
        use_arm = r.random() < p_arm
        if use_arm:
            img, _, _ = lib.paste(twin.render(p, None), pu, r); n_arm += 1
        else:
            img = twin.render(p, pu if r.random() < 0.9 else None)
        X[k] = prep(randomise(img, r, blobs=not use_arm)); Y[k] = label(p)
    return X, Y, n_arm


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 12000; EP = int(sys.argv[2]) if len(sys.argv) > 2 else 10; t0 = time.time()
    r = np.random.default_rng(1)                       # identical test frames to sim2real_pose.py
    test_clear = r.choice(np.where(conf & is_test)[0], 2000, replace=False)
    occl_pool = np.where(is_test & (T[:, 3] >= 0.9) & (vf >= 0.3) & (vf < 0.6))[0]; test_occl = r.choice(occl_pool, min(600, len(occl_pool)), replace=False)
    Xc, Yc = make_real(test_clear); Xo, Yo = make_real(test_occl)
    lib = ArmLibrary(~is_test); print('arm library', len(lib.idx), 'frames, %.0fs' % (time.time() - t0), flush=True)
    from twin import Twin
    from twin2 import Twin2
    only = sys.argv[3:] or ['twin_randomised_arm', 'twin2_randomised_arm']
    prev = json.load(open(f'{D}/sim2real_arm.json')) if _os.path.exists(f'{D}/sim2real_arm.json') else {}
    res = {**prev, 'n_train_images': N, 'epochs': EP, 'test_real_frames_clear': len(test_clear), 'test_real_frames_partly_hidden': len(test_occl),
           'arm_library_frames': int(len(lib.idx)), 'note': 'Same test frames and labels as sim2real_pose.json. Arm cut-outs come only from training-episode frames.'}
    for name, mk in [('twin_randomised_arm', Twin), ('twin2_randomised_arm', Twin2)]:
        if name not in only: continue
        tw = mk()
        X, Y, n_arm = make_sim(N, tw, lib, seed=2); net = train(X, Y, EP)
        res[name] = {'images_with_real_arm': n_arm, 'real_clear': evaluate(net, Xc, Yc), 'real_partly_hidden': evaluate(net, Xo, Yo)}
        torch.save(net.state_dict(), f'{D}/pose_net_{name}.pt')
        print(name, res[name], '%.0fs' % (time.time() - t0), flush=True)
        json.dump(res, open(f'{D}/sim2real_arm.json', 'w'), indent=1)
        del X, Y, net
