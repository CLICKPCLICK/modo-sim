"""Download part of the real Push-T dataset (Diffusion Policy, Columbia; Open X-Embodiment copy)
and extract frames of the fixed camera plus a red-T mask for each frame.

    python scripts/real2sim/fetch_real_pusht.py --shards 0 5 13 21 --every 12 --out runs/real_pusht

Needs `gsutil` and `pip install tfrecord`. Data: gs://gresearch/robotics/columbia_cairlab_pusht_real/0.1.0
(122 training episodes, 320x240 images). Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""
import argparse, io, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

BUCKET = "gs://gresearch/robotics/columbia_cairlab_pusht_real/0.1.0"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--shards", type=int, nargs="+", default=[0, 5, 13, 21])
    p.add_argument("--every", type=int, default=12, help="keep every n-th frame")
    p.add_argument("--out", type=Path, default=Path("runs/real_pusht"))
    a = p.parse_args()
    from tfrecord.reader import tfrecord_loader
    a.out.mkdir(parents=True, exist_ok=True)
    frames = []
    for s in a.shards:
        f = a.out / f"columbia_cairlab_pusht_real-train.tfrecord-{s:05d}-of-00032"
        if not f.exists():
            subprocess.run(["gsutil", "-q", "cp", f"{BUCKET}/{f.name}", str(f)], check=True)
        for ep in tfrecord_loader(str(f), None):
            imgs = ep["steps/observation/image"]
            frames += [np.array(Image.open(io.BytesIO(bytes(imgs[i]))).convert("RGB")) for i in range(0, len(imgs), a.every)]
    F = np.stack(frames)
    r, g, b = (F[..., i].astype(int) for i in range(3))
    np.save(a.out / "frames.npy", F)
    np.save(a.out / "red.npy", (r > 120) & (r - g > 60) & (r - b > 60))
    print(f"{len(F)} frames -> {a.out}")


if __name__ == "__main__":
    main()
