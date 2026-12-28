# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Camera model for pixel world models (issue #465): fit it to real Push-T frames, preview it, score with it.

    # fit from real frames: a folder of images or a video (frames are centre-cropped and resized to 128 x 128)
    python benchmarks/camera_model.py fit --frames path/to/real_pusht_video.mp4 --out camera_pusht.json
    # a clean render next to the same render through the camera
    python benchmarks/camera_model.py preview --camera camera_pusht.json --out camera_before_after.png
    # score a pixel world model on camera frames
    modo-eval --world-model wm.pt --camera camera_pusht.json --out result_camera.json

``fit`` compares the real frames with clean Modo renders of the benchmark's start states (``--clean-seeds``) and
writes the fitted model with the statistics of the real frames, the clean renders and the renders through the
fitted camera. ``preview --example`` uses illustrative parameters instead of a fitted file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.real.camera import CameraModel, _cv2, fit  # noqa: E402

SIZE = 128
# Illustrative parameters for the docs' before/after picture; not fitted to any camera.
EXAMPLE = CameraModel(gain=0.9, offset=12.0, blur_px=3, blur_angle_deg=30.0, noise_sigma=6.0, jpeg_quality=40)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")


def square(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Centre-crop to a square and resize to ``size`` x ``size`` (area interpolation), RGB uint8."""
    cv2 = _cv2()

    h, w = img.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return cv2.resize(np.ascontiguousarray(img[y:y + s, x:x + s]), (size, size), interpolation=cv2.INTER_AREA)


def read_frames(path: Path, max_frames: int = 200, size: int = SIZE) -> list[np.ndarray]:
    """Real frames from a folder of images or a video file, evenly spaced, RGB, ``size`` x ``size``."""
    cv2 = _cv2()

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        step = max(1, len(files) // max_frames)
        imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in files[::step][:max_frames]]
    else:
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
        want = set(np.linspace(0, max(n - 1, 0), min(max_frames, n)).astype(int).tolist())
        imgs, i = [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i in want:
                imgs.append(f)
            i += 1
        cap.release()
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        raise SystemExit(f"no frames read from {path}")
    return [square(im[..., ::-1], size) for im in imgs]


def clean_renders(n: int, first_seed: int = 200_000) -> list[np.ndarray]:
    """Clean Modo renders of the benchmark's start states."""
    import gymnasium as gym

    import modo_sim.env  # noqa: F401

    env = gym.make("ModoPushT-v0", obs_mode="rgb_state").unwrapped
    try:
        return [env.reset(seed=s)[0]["rgb"].copy() for s in range(first_seed, first_seed + n)]
    finally:
        env.close()


def do_fit(a) -> int:
    real = read_frames(a.frames, a.max_frames)
    r = fit(real, clean_renders(a.clean_seeds), seed=a.seed)
    doc = {"source": a.frames.name, "frames": len(real), "clean_seeds": a.clean_seeds, "model": r["model"].to_dict(),
           "real": r["real"], "clean": r["clean"], "fitted": r["fitted"]}
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    m = r["model"]
    print(f"gain {m.gain:.2f}, offset {m.offset:.1f}, blur {m.blur_px} px, noise {m.noise_sigma:.1f}, "
          f"JPEG quality {m.jpeg_quality}")
    return 0


def preview_image(model: CameraModel, seed: int = 200_000, scale: int = 3) -> np.ndarray:
    """A clean render and the same render through ``model``, side by side, enlarged ``scale`` times, labelled."""
    cv2 = _cv2()

    clean = clean_renders(1, seed)[0]
    cam = model.apply_frames(clean[None], seed)[0]
    big = [cv2.resize(x, (SIZE * scale, SIZE * scale), interpolation=cv2.INTER_NEAREST) for x in (clean, cam)]
    gap = np.full((SIZE * scale, 8, 3), 255, np.uint8)
    img = np.concatenate([big[0], gap, big[1]], axis=1)
    band = np.full((28, img.shape[1], 3), 255, np.uint8)
    for text, x in (("clean render", 8), ("through the camera model", SIZE * scale + 16)):
        cv2.putText(band, text, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([band, img], axis=0)


def do_preview(a) -> int:
    cv2 = _cv2()

    if a.example:
        model = EXAMPLE
    elif a.camera is not None:
        d = json.loads(a.camera.read_text())
        model = CameraModel.from_dict(d.get("model", d))
    else:
        raise SystemExit("give --camera FILE or --example")
    img = preview_image(model, a.seed)
    cv2.imwrite(str(a.out), img[..., ::-1])
    print(f"wrote {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit a camera model to real frames")
    f.add_argument("--frames", type=Path, required=True, help="folder of images or a video file")
    f.add_argument("--max-frames", type=int, default=200)
    f.add_argument("--clean-seeds", type=int, default=30)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("preview", help="a clean render next to the same render through the camera")
    v.add_argument("--camera", type=Path, default=None)
    v.add_argument("--example", action="store_true", help="illustrative parameters, not a fitted camera")
    v.add_argument("--seed", type=int, default=200_000)
    v.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    return do_fit(a) if a.cmd == "fit" else do_preview(a)


if __name__ == "__main__":
    raise SystemExit(main())
