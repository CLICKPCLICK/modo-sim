# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Pre-compute the runs shown by the static demo page (demo_space/static/index.html).

Each run is one policy from one start seed, in real MuJoCo and inside Modo World Model v0,
exactly as ``app.py`` does it. Writes one side-by-side MP4 per run and ``runs.json`` with
the coverage curves.

    python demo_space/build_static.py --out docs/demo
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

import app

PICKS = {
    "expert": "Scripted expert",
    "dp100k": "Diffusion Policy, fully trained (100k steps)",
    "dp10k": "Diffusion Policy, early checkpoint (10k steps)",
    "random": "Random motion",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 12, 23, 42, 77])
    a = p.parse_args()
    (a.out / "videos").mkdir(parents=True, exist_ok=True)
    runs = []
    for key, name in PICKS.items():
        for seed in a.seeds:
            t0 = time.time()
            video, real, imagined = app.simulate(name, seed)
            shutil.copy(video, a.out / "videos" / f"{key}_s{seed}.mp4")
            runs.append({"policy": key, "policy_name": name, "seed": seed,
                         "real": np.round(real, 3).tolist(), "imagined": np.round(imagined, 3).tolist()})
            print(f"{key} seed {seed}: real {real[-1]:.2f} imagined {imagined[-1]:.2f} ({time.time() - t0:.0f}s)",
                  flush=True)
    meta = {"dt": app.BACKEND.dt * 10, "horizon": app.HORIZON, "context": app.WM.context,
            "world_model": "clickpclick/modo-fidelity-kit world_model/wm.pt",
            "policies": PICKS, "runs": runs}
    (a.out / "runs.json").write_text(json.dumps(meta, separators=(",", ":")))


if __name__ == "__main__":
    main()
