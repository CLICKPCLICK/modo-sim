# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Second real Push-T dataset: ``swarajgosavi/kikobot_pusht_real_v2`` (SO-100 arm, Apache-2.0) for the real-data tools.

    python scripts/real2sim/load_kikobot_pusht.py --src <local copy of the dataset> --out runs/real_kikobot/data.parquet

Source: https://huggingface.co/datasets/swarajgosavi/kikobot_pusht_real_v2, licence Apache-2.0 (dataset card).
LeRobot v2.0 layout: ``meta/info.json`` and ``data/chunk-000/episode_XXXXXX.parquet`` with ``episode_index``,
``frame_index``, ``timestamp`` and ``observation.state``, the six SO-100 joint positions in degrees
(``main_shoulder_pan, main_shoulder_lift, main_elbow_flex, main_wrist_flex, main_wrist_roll, main_gripper``),
recorded at 30 Hz with two cameras (``laptop``, ``phone``; AV1 video, not read here).

The dataset records the arm, not the pusher position, so this loader computes the tool position by forward
kinematics of the SO-ARM100 model shipped with Modo (MuJoCo Menagerie, the arm's real dimensions, not the scaled
copy of ``ModoArmPushT-v0``). It writes the format ``scripts/real2sim/replay_episodes.py --data`` reads: one row
per kept frame with ``episode_index``, ``frame_index`` and ``observation.state`` = tool x, y in the arm's base
frame (metres), downsampled to 10 Hz (every 3rd frame), the rate the replay assumes.

Assumptions (check them on the real data; the Kaggle notebook prints the tool path so they can be judged):

* joint angles are degrees, zero at the Menagerie model's zero pose, same signs; ``--offsets-deg`` and
  ``--signs`` correct a different calibration;
* the tool point is the fixed jaw's tip (``--tip`` in the fixed-jaw frame, metres);
* the table is the arm's base plane; only x, y are used.

The block is not recorded either. Its pose comes from the cameras as for the first dataset
(``scripts/real2sim/dynamics/track_t.py``), after calibrating this dataset's camera with
``scripts/real2sim/calibrate_camera.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ID = "swarajgosavi/kikobot_pusht_real_v2"
SOURCE_URL = f"https://huggingface.co/datasets/{REPO_ID}"
LICENSE = "apache-2.0"
JOINTS = ("main_shoulder_pan", "main_shoulder_lift", "main_elbow_flex", "main_wrist_flex", "main_wrist_roll",
          "main_gripper")
MODEL_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
FPS, TARGET_FPS = 30, 10
DEFAULT_TIP = (0.0, -0.1, 0.0)   # metres in the Fixed_Jaw frame: about the tip of the fixed jaw


class ArmFK:
    """Tool position of the SO-ARM100 (Menagerie model) for joint angles in degrees."""

    def __init__(self, offsets_deg=(0, 0, 0, 0, 0, 0), signs=(1, 1, 1, 1, 1, 1), tip=DEFAULT_TIP) -> None:
        import mujoco

        from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

        import xml.etree.ElementTree as ET

        path = DEFAULT_SCENE_PATH.parent / "so_arm100" / "so_arm100.xml"
        # Kinematics only: drop meshes and geoms (bodies keep explicit inertials, so the tree still compiles).
        root = ET.parse(path).getroot()
        for parent in list(root.iter()):
            for child in list(parent):
                if child.tag in ("asset", "geom", "contact", "actuator", "keyframe"):
                    parent.remove(child)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.qadr = [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)])
                     for j in MODEL_JOINTS]
        self.body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
        self.base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Base")
        self.offsets = np.radians(np.asarray(offsets_deg, float))
        self.signs = np.asarray(signs, float)
        self.tip = np.asarray(tip, float)

    def tool_xyz(self, joints_deg: np.ndarray) -> np.ndarray:
        """(N, 6) joint angles in degrees -> (N, 3) tool positions in the base frame (metres)."""
        import mujoco

        out = np.empty((len(joints_deg), 3))
        for i, q in enumerate(np.asarray(joints_deg, float)):
            self.data.qpos[self.qadr] = self.signs * np.radians(q) + self.offsets
            mujoco.mj_kinematics(self.model, self.data)
            R = self.data.xmat[self.body].reshape(3, 3)
            world = self.data.xpos[self.body] + R @ self.tip
            Rb = self.data.xmat[self.base].reshape(3, 3)
            out[i] = Rb.T @ (world - self.data.xpos[self.base])
        return out


def read_episodes(src: Path) -> list:
    """Per-episode tables (pandas DataFrames) of a local copy in the LeRobot v2.0 layout, in episode order."""
    import pandas as pd

    info = json.loads((src / "meta" / "info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    if list(names) != list(JOINTS):
        raise ValueError(f"unexpected observation.state names {names}; expected {list(JOINTS)}")
    files = sorted(src.glob("data/chunk-*/episode_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data/chunk-*/episode_*.parquet under {src}")
    return [pd.read_parquet(f).sort_values("frame_index") for f in files]


def convert(src: Path, fk: ArmFK | None = None, every: int = FPS // TARGET_FPS):
    """The replay format as a DataFrame: episode_index, frame_index (renumbered at 10 Hz), observation.state."""
    import pandas as pd

    fk = fk or ArmFK()
    rows = []
    for ep in read_episodes(src):
        ep = ep.iloc[::every]
        q = np.stack(ep["observation.state"].to_numpy()).astype(float)
        xy = fk.tool_xyz(q)[:, :2].astype(np.float32)
        for k, (e, p) in enumerate(zip(ep["episode_index"].to_numpy(), xy)):
            rows.append({"episode_index": int(e), "frame_index": k, "observation.state": p.tolist()})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, required=True, help="Local copy of the dataset (meta/ and data/).")
    p.add_argument("--out", type=Path, required=True, help="Output parquet for replay_episodes.py --data.")
    p.add_argument("--offsets-deg", type=float, nargs=6, default=[0] * 6)
    p.add_argument("--signs", type=float, nargs=6, default=[1] * 6)
    p.add_argument("--tip", type=float, nargs=3, default=list(DEFAULT_TIP))
    a = p.parse_args(argv)
    d = convert(a.src, ArmFK(a.offsets_deg, a.signs, a.tip))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(a.out)
    xy = np.stack(d["observation.state"].to_numpy())
    print(f"{d.episode_index.nunique()} episodes, {len(d)} frames at {TARGET_FPS} Hz -> {a.out}; "
          f"tool x {xy[:, 0].min():.3f}..{xy[:, 0].max():.3f} m, y {xy[:, 1].min():.3f}..{xy[:, 1].max():.3f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
