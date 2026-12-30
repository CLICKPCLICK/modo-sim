# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Track the T and the pusher tip from AprilTags in decoded clips, for replay.py (issue #425).

    python scripts/real2sim/home/decode.py VIDEO [VIDEO ...] --out runs/home_tags
    python scripts/real2sim/home/track_tags.py --frames-dir runs/home_tags --setup tags.json --dims-cm 13.2 4 14 4
    python scripts/real2sim/home/replay.py --frames-dir runs/home_tags --tip-radius 0.0037 --out home_tags_dynamics.json

``tags.json``: ``{"table_xy": {"0": [x, y], "1": ..., "2": ..., "3": ...}, "block_offset": [ox, oy],
"block_yaw_offset": 0.0}`` in metres; see README.md for printing and placing the tags. Writes clipNN_track.npz
per clip and template.json (the measured T, 1 px = 1 mm), the layout replay.py reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from modo_sim.real.tag_track import PX_PER_M, TagSetup, to_replay_track, track_frames  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames-dir", type=Path, required=True)
    p.add_argument("--setup", type=Path, required=True)
    p.add_argument("--dims-cm", type=float, nargs=4, required=True, metavar=("BAR_L", "BAR_W", "STEM_L", "STEM_W"))
    a = p.parse_args(argv)
    cfg = json.loads(a.setup.read_text())
    setup = TagSetup({int(k): v for k, v in cfg["table_xy"].items()}, cfg.get("block_offset", (0.0, 0.0)),
                     float(cfg.get("block_yaw_offset", 0.0)))
    dims_m = np.asarray(a.dims_cm) / 100.0
    clips = sorted(a.frames_dir.glob("clip??.npy"))
    if not clips:
        p.error(f"no clipNN.npy under {a.frames_dir} (run decode.py first)")
    (a.frames_dir / "template.json").write_text(json.dumps(
        {"dims_px": (dims_m * PX_PER_M).tolist(), "dims_cm": a.dims_cm, "tracker": "apriltag"}, indent=2))
    for c in clips:
        tr = to_replay_track(track_frames(np.load(c, mmap_mode="r"), setup), dims_m)
        np.savez(c.with_name(c.stem + "_track.npz"), **tr)
        print(c.stem, "frames", len(tr["iou"]), "block seen", int(tr["iou"].sum()),
              "pusher seen", int(np.isfinite(tr["tip"][:, 0]).sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
