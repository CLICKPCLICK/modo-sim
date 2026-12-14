# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Replay real pusher motion in a Modo MuJoCo scene and compare the T-block with the tracked real T."""
import os as _os
from pathlib import Path as _P
D = _os.environ.get('MODO_REAL_DIR', 'runs/real_pusht_lerobot')
REPO = _P(__file__).resolve().parents[3]
import numpy as np, mujoco, re
from pathlib import Path
BASE_XML = (REPO / 'modo_sim/physics/assets/push_t.xml').read_text()
SCALE = float(np.load(f'{D}/s_h.npy')[0])      # real T = SCALE * Modo T
CENTER = np.array([0.53, 0.0])                 # real robot-frame point mapped to Modo origin

DEFAULT = dict(fl_xy=2.5, damp_xy=4.0, fl_yaw=0.08, damp_yaw=0.04, mu=0.3, mu_p=0.2, density=800.0, radius=0.022)

def make_xml(p):
    x = BASE_XML
    x = re.sub(r'\s*<geom name="rail_[^>]*/>', '', x)                       # real table has no rails
    x = x.replace('size="0.45 0.45 0.025"', 'size="2 2 0.025"')
    x = x.replace('range="-0.315 0.315" limited="true"', 'limited="false"').replace('ctrlrange="-0.315 0.315" ctrllimited="true"', 'ctrllimited="false"')
    for j in ('t_x', 't_y'):
        x = re.sub(rf'(<joint name="{j}"[^>]*damping=")[^"]*(" frictionloss=")[^"]*', rf'\g<1>{p["damp_xy"]}\g<2>{p["fl_xy"]}', x)
    x = re.sub(r'(<joint name="t_yaw"[^>]*damping=")[^"]*(" frictionloss=")[^"]*', rf'\g<1>{p["damp_yaw"]}\g<2>{p["fl_yaw"]}', x)
    x = x.replace('density="800" friction="0.3 0.005 0.0001"', f'density="{p["density"]}" friction="{p["mu"]} 0.005 0.0001"')
    x = x.replace('size="0.022 0.022" density="1200" friction="0.2 0.005 0.0001"', f'size="{p["radius"]} 0.022" density="1200" friction="{p["mu_p"]} 0.005 0.0001"')
    return x

class Sim:
    def __init__(self, p):
        self.p = dict(DEFAULT, **p)
        self.m = mujoco.MjModel.from_xml_path if False else None
        self.model = mujoco.MjModel.from_xml_string(make_xml(self.p))
        self.data = mujoco.MjData(self.model)
        q = lambda n: self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        self.iq = [q(n) for n in ('t_x', 't_y', 't_yaw', 'pusher_x', 'pusher_y')]
    def rollout(self, t0, pusher_real):
        """t0: real T pose (x, y, yaw) in robot frame; pusher_real: (H+1, 2) real pusher positions at 10 Hz.
        Returns the simulated T pose (robot frame) after each 10 Hz frame, shape (H, 3)."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        to_m = lambda xy: (np.asarray(xy) - CENTER) / SCALE
        tx, ty = to_m(t0[:2]); px, py = to_m(pusher_real[0])
        d.qpos[self.iq] = [tx, ty, t0[2], px, py]; d.ctrl[:] = [px, py]
        mujoco.mj_forward(m, d)
        out = []
        P = to_m(pusher_real)
        for k in range(len(P) - 1):
            for j in range(1, 6):                        # 5 Modo steps (50 Hz) per real frame (10 Hz)
                d.ctrl[:] = P[k] + (P[k + 1] - P[k]) * j / 5
                mujoco.mj_step(m, d, nstep=10)
            out.append([d.qpos[self.iq[0]] * SCALE + CENTER[0], d.qpos[self.iq[1]] * SCALE + CENTER[1], d.qpos[self.iq[2]]])
        return np.array(out)
