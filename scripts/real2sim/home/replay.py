# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Replay a hand-held pusher's tracked path in Modo's MuJoCo scene and compare the block with the video.

The camera looks straight down, so pixels map to the table by one scale per clip. If the box was measured
(template.json has dims_cm), its real size sets that scale; otherwise its bar is given Modo's bar length
(18 cm). Every error is also reported as a fraction of the bar length, which does not depend on that.

For every 1 s window (10 frames at 10 Hz) whose first and last frames are well tracked and in which the
pusher stays near the block in every frame without jumps, and touches it at least once, the block starts at its tracked pose,
the pusher follows its tracked path, and the block's pose after 1 s is compared with the tracked one.
Compared: a block that does not move, Modo's default physics, and physics fitted on other clips
(leave-two-clips-out folds, so no test clip is used for fitting).

    python scripts/real2sim/home/replay.py --frames-dir runs/home_pusht --out research/results/real/home_pusht_dynamics.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[3]
BASE = (REPO / "modo_sim/physics/assets/push_t.xml").read_text()
MODO_BAR = 0.18          # metres: bar length used when the box was not measured
HEIGHT = 0.03            # metres (not observed; enters only through mass)
MOVED = 0.01            # metres: windows in which the block moved at least this much
TIP_RADIUS = 0.004       # the pusher is the point of the stick nearest the block: a thin rod
CONTACT_PX = 6.0
NEAR_PX = 50.0           # the pusher stays this close to the block for the whole window
MAX_STEP = 0.04          # metres per frame: larger jumps mean the pusher was confused with something else
DEFAULT = dict(fl_xy=2.5, damp_xy=4.0, fl_yaw=0.08, damp_yaw=0.04, mu=0.3)
FIT_KEYS = ("fl_xy", "damp_xy", "fl_yaw", "damp_yaw", "mu")


def make_xml(dims_m, p):
    Lb, Wb, Ls, Ws = dims_m
    x = BASE
    x = re.sub(r'\s*<geom name="rail_[^>]*/>', "", x)
    x = re.sub(r'\s*<geom name="target_[^>]*/>', "", x)
    x = x.replace('size="0.45 0.45 0.025"', 'size="3 3 0.025"')
    x = x.replace('range="-0.315 0.315" limited="true"', 'limited="false"')
    x = x.replace('ctrlrange="-0.315 0.315" ctrllimited="true"', 'ctrllimited="false"')
    x = re.sub(r'<geom name="t_block_bar"[^>]*/>',
               f'<geom name="t_block_bar" type="box" pos="0 0 0" size="{Lb / 2:.5f} {Wb / 2:.5f} {HEIGHT / 2:.5f}" '
               f'density="800" friction="{p["mu"]} 0.005 0.0001" contype="1" conaffinity="1"/>', x)
    x = re.sub(r'<geom name="t_block_stem"[^>]*/>',
               f'<geom name="t_block_stem" type="box" pos="0 {-(Wb / 2 + Ls / 2):.5f} 0" size="{Ws / 2:.5f} {Ls / 2:.5f} {HEIGHT / 2:.5f}" '
               f'density="800" friction="{p["mu"]} 0.005 0.0001" contype="1" conaffinity="1"/>', x)
    for j in ("t_x", "t_y"):
        x = re.sub(rf'(<joint name="{j}"[^>]*damping=")[^"]*(" frictionloss=")[^"]*', rf'\g<1>{p["damp_xy"]}\g<2>{p["fl_xy"]}', x)
    x = re.sub(r'(<joint name="t_yaw"[^>]*damping=")[^"]*(" frictionloss=")[^"]*', rf'\g<1>{p["damp_yaw"]}\g<2>{p["fl_yaw"]}', x)
    x = re.sub(r'(<geom name="pusher[^"]*" type="cylinder" size=")[\d.]+', rf'\g<1>{TIP_RADIUS}', x)
    return x


class Sim:
    def __init__(self, dims_m, p):
        self.model = mujoco.MjModel.from_xml_string(make_xml(dims_m, dict(DEFAULT, **p)))
        self.data = mujoco.MjData(self.model)
        q = lambda n: self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]  # noqa: E731
        self.iq = [q(n) for n in ("t_x", "t_y", "t_yaw", "pusher_x", "pusher_y")]

    def rollout(self, t0, pusher):
        """t0: block pose (x, y, yaw) in metres; pusher: (H+1, 2) path at 10 Hz. Returns the block pose after H frames."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.iq] = [t0[0], t0[1], t0[2], pusher[0, 0], pusher[0, 1]]
        d.ctrl[:] = pusher[0]
        mujoco.mj_forward(m, d)
        for k in range(len(pusher) - 1):
            for j in range(1, 6):
                d.ctrl[:] = pusher[k] + (pusher[k + 1] - pusher[k]) * j / 5
                mujoco.mj_step(m, d, nstep=10)
        return np.array([d.qpos[self.iq[0]], d.qpos[self.iq[1]], d.qpos[self.iq[2]]])


def to_world(tr, s):
    """Pixels (image y down) to metres (y up); image yaw to Modo yaw (stem along -y of the block frame)."""
    t = np.c_[tr["t"][:, 0] * s, -tr["t"][:, 1] * s, np.pi - tr["t"][:, 2]]
    tip = np.c_[tr["tip"][:, 0] * s, -tr["tip"][:, 1] * s]
    return t, tip


def windows(frames_dir, clips, dims_px, H=10, bar_m=MODO_BAR):
    out = []
    for c in clips:
        tr = np.load(frames_dir / f"{c}_track.npz")
        s = bar_m / (dims_px[0] * float(tr["scale"]))          # metres per pixel in this clip
        t, tip = to_world(tr, s)
        good = (tr["iou"] > 0.85) & (tr["inside"] > 0.98)
        seen = np.isfinite(tip[:, 0])
        touch = tr["tip_dist"] < CONTACT_PX
        for i in range(0, len(t) - H, 2):
            j = i + H
            near = seen[i:j + 1].all() and (tr["tip_dist"][i:j + 1] < NEAR_PX).all()
            steady = near and np.max(np.hypot(*np.diff(tip[i:j + 1], axis=0).T)) < MAX_STEP
            if good[i] and good[j] and steady and touch[i:j].any():
                out.append(dict(clip=c, i=i, t0=t[i], t1=t[j], pusher=tip[i:j + 1].copy()))
    return out


def ang(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


BAR = MODO_BAR  # set in main(): the bar length used for this data set


def errors(pred, wins):
    pos = np.array([np.hypot(*(p[:2] - w["t1"][:2])) for p, w in zip(pred, wins)])
    yaw = np.array([abs(ang(p[2] - w["t1"][2])) for p, w in zip(pred, wins)])
    return pos, yaw


def run(sim, wins):
    return [sim.rollout(w["t0"], w["pusher"]) for w in wins]


def loss(theta, dims_m, wins):
    p = dict(zip(FIT_KEYS, np.exp(theta)))
    pos, yaw = errors(run(Sim(dims_m, p), wins), wins)
    return float(np.mean(pos / BAR) + np.mean(yaw) / np.pi)


def summary(pos, yaw):
    return {"n_windows": int(pos.size), "pos_cm_median": float(np.median(pos) * 100), "pos_cm_mean": float(np.mean(pos) * 100),
            "pos_bar_frac_median": float(np.median(pos) / BAR), "yaw_deg_median": float(np.degrees(np.median(yaw))),
            "yaw_deg_mean": float(np.degrees(np.mean(yaw)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames-dir", type=Path, required=True)
    ap.add_argument("--min-iou", type=float, default=0.8, help="Clips with a lower median IoU are left out.")
    ap.add_argument("--tip-radius", type=float, default=None, help="Pusher radius in metres (default 4 mm).")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    global BAR, TIP_RADIUS
    tj = json.loads((a.frames_dir / "template.json").read_text())
    dims_px = np.array(tj["dims_px"])
    if tj.get("dims_cm"):
        dims_m = np.array(tj["dims_cm"]) / 100.0
    else:
        dims_m = dims_px * MODO_BAR / dims_px[0]
    BAR = float(dims_m[0])
    if a.tip_radius:
        TIP_RADIUS = a.tip_radius
    clips, dropped = [], {}
    for f in sorted(a.frames_dir.glob("clip??_track.npz")):
        med = float(np.median(np.load(f)["iou"]))
        (clips.append(f.stem[:6]) if med >= a.min_iou else dropped.__setitem__(f.stem[:6], med))
    folds = [clips[k::4] for k in range(4)]                      # four folds: every clip is tested once
    res = {"clips": clips, "dropped_clips_median_iou": dropped, "dims_m": dims_m.tolist(), "box_measured": bool(tj.get("dims_cm")),
           "tip_radius_m": TIP_RADIUS, "folds": []}
    allw = {"static": [], "default": [], "fitted": []}
    moves = []
    for test in folds:
        train = [c for c in clips if c not in test]
        tw, ew = windows(a.frames_dir, train, dims_px, bar_m=BAR), windows(a.frames_dir, test, dims_px, bar_m=BAR)
        x0 = np.log([DEFAULT[k] for k in FIT_KEYS])
        sub = tw[:: max(1, len(tw) // 150)]
        r = minimize(loss, x0, args=(dims_m, sub), method="Nelder-Mead", options={"maxiter": 160, "xatol": 0.02, "fatol": 1e-4})
        fitted = dict(zip(FIT_KEYS, np.exp(r.x)))
        stat = errors([w["t0"] for w in ew], ew)
        dflt = errors(run(Sim(dims_m, {}), ew), ew)
        fit = errors(run(Sim(dims_m, fitted), ew), ew)
        for k, v in (("static", stat), ("default", dflt), ("fitted", fit)):
            allw[k].append(v)
        moves.append(stat[0])
        res["folds"].append({"test_clips": test, "n_train_windows": len(tw), "fitted_params": fitted,
                             "static": summary(*stat), "default": summary(*dflt), "fitted": summary(*fit)})
        print(test, len(ew), "windows | static %.2f cm | default %.2f cm | fitted %.2f cm" % (
            np.median(stat[0]) * 100, np.median(dflt[0]) * 100, np.median(fit[0]) * 100), flush=True)
    res["pooled"] = {k: summary(np.concatenate([v[0] for v in allw[k]]), np.concatenate([v[1] for v in allw[k]])) for k in allw}
    mv = np.concatenate(moves) > MOVED
    res["pooled_block_moved_over_1cm"] = {k: summary(np.concatenate([v[0] for v in allw[k]])[mv],
                                                     np.concatenate([v[1] for v in allw[k]])[mv]) for k in allw}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    for k, v in res["pooled_block_moved_over_1cm"].items():
        print(f"moved>1cm {k:8s} median {v['pos_cm_median']:.2f} cm ({v['pos_bar_frac_median']:.3f} bar), yaw {v['yaw_deg_median']:.1f} deg, n={v['n_windows']}")
    for k, v in res["pooled"].items():
        print(f"{k:8s} median {v['pos_cm_median']:.2f} cm ({v['pos_bar_frac_median']:.3f} bar), yaw {v['yaw_deg_median']:.1f} deg, n={v['n_windows']}")
    print("->", a.out)


if __name__ == "__main__":
    main()
