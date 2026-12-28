# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Start a Modo Push-T episode from a photo of a real T (issue #415). [EXPERIMENTAL]

Mark four or more table points in the photo whose Modo coordinates you know (metres, origin at the centre of the
goal T, x to the right and y away from you in the overhead view), for example the corners of an A4 sheet laid with
its centre on the goal:

    python examples/start_from_photo.py --photo table.jpg \\
        --point 412,630=-0.105,-0.1485 --point 1210,622=0.105,-0.1485 \\
        --point 1188,1301=0.105,0.1485 --point 430,1312=-0.105,0.1485 \\
        --t-color 30,110,200 --pusher-xy 0 -0.25 --out start.json --preview start.png

``--t-color`` and ``--pusher-color`` (RGB 0-255) repaint the real colours in Modo's, as the pose reader finds the
block by colour; leave them out for a blue T and red pusher. Without a pusher in view give ``--pusher-xy``. The
start pose is written as JSON for ``env.reset(options={"start_pose": ...})``; ``--preview`` saves the rectified photo
next to Modo's render of that start. ``--self-test N`` prints the error of the whole chain on N rendered frames
seen through random camera tilts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modo_sim.real.photo_start import error_report, recolour, rectify, start_pose  # noqa: E402


def _point(text: str) -> tuple[tuple[float, float], tuple[float, float]]:
    px, _, m = text.partition("=")
    u, v = (float(x) for x in px.split(","))
    x, y = (float(t) for t in m.split(","))
    return (u, v), (x, y)


def _rgb(text: str | None):
    return None if text is None else [float(x) for x in text.split(",")]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--photo", type=Path)
    p.add_argument("--point", action="append", default=[], help="photo pixel u,v = table point x,y in metres")
    p.add_argument("--t-color", default=None)
    p.add_argument("--pusher-color", default=None)
    p.add_argument("--tolerance", type=float, default=60.0)
    p.add_argument("--pusher-xy", type=float, nargs=2, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--preview", type=Path, default=None)
    p.add_argument("--self-test", type=int, default=None, metavar="N")
    a = p.parse_args(argv)
    if a.self_test is not None:
        print(json.dumps(error_report(a.self_test)["summary"], indent=1))
        return 0
    if a.photo is None or len(a.point) < 4:
        p.error("give --photo and at least four --point (or --self-test N)")
    from PIL import Image

    photo = np.asarray(Image.open(a.photo).convert("RGB"))
    pairs = [_point(t) for t in a.point]
    frame = rectify(photo, [q[0] for q in pairs], [q[1] for q in pairs])
    frame = recolour(frame, _rgb(a.t_color), _rgb(a.pusher_color), a.tolerance)
    pose = start_pose(frame, a.pusher_xy)
    print(json.dumps(pose))
    if a.out is not None:
        a.out.write_text(json.dumps(pose, indent=1) + "\n")
    if a.preview is not None:
        import gymnasium as gym

        import modo_sim  # noqa: F401

        env = gym.make("ModoPushT-v0", obs_mode="rgb_state").unwrapped
        obs, _ = env.reset(seed=0, options={"start_pose": pose})
        env.close()
        Image.fromarray(np.concatenate([frame, obs["rgb"]], 1)).save(a.preview)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
