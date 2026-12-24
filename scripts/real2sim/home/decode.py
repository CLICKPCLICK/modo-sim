# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Decode phone videos of hand-pushed Push-T to 10 Hz frame arrays (clipNN.npy, BGR) for track.py.

    python scripts/real2sim/home/decode.py VIDEO [VIDEO ...] --out runs/home_pusht

Byte-identical videos are decoded once.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("videos", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seen, meta, n = set(), {}, 0
    for v in sorted(a.videos):
        h = hashlib.md5(v.read_bytes()).hexdigest()
        if h in seen:
            print("skip duplicate", v.name)
            continue
        seen.add(h)
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames, k, t_next = [], 0, 0.0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if k / fps + 1e-9 >= t_next:
                frames.append(f)
                t_next += 1.0 / a.hz
            k += 1
        name = f"clip{n:02d}"
        np.save(a.out / f"{name}.npy", np.stack(frames))
        meta[name] = {"source": v.name, "fps": fps, "frames": len(frames)}
        print(name, v.name, len(frames))
        n += 1
    (a.out / "clips.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
