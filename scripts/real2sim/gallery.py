# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Real Push-T frames next to Modo's render of the same state, for the docs gallery (issue #422).

For chosen frames of the real Push-T dataset of Diffusion Policy (Columbia; CC BY 4.0), the tracked T pose and the
recorded pusher position are mapped into Modo's frame (``(robot xy - centre) / scale``, as
``scripts/real2sim/dynamics/replay.py`` does), Modo's MuJoCo scene is set to that state and rendered from its
overhead camera, and a two-panel image (real frame | Modo render) is written with its alt text.

Needs the outputs of ``scripts/real2sim/dynamics/run_all.sh`` steps 1 to 5 (``frames.npy``, ``data.parquet``,
``s_h.npy``, ``t_track.npy``) in ``$MODO_REAL_DIR``.

    MUJOCO_GL=egl python scripts/real2sim/gallery.py --frames 1200 5400 9800 15200 --out docs/assets/real_gallery

Writes ``frame_NNNNN.png`` per frame and ``gallery.json`` (file, frame, episode, poses, alt text), which the docs
page uses. Frames whose T is not well tracked (fit score below ``--min-score``) are refused.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

CENTER = np.array([0.53, 0.0])     # the real robot-frame point mapped to Modo's origin (replay.py)


def to_modo(xy: np.ndarray, scale: float) -> np.ndarray:
    return (np.asarray(xy, float) - CENTER) / scale


def render_modo(t_pose: np.ndarray, pusher: np.ndarray, size: int = 240) -> np.ndarray:
    from modo_sim.physics.mujoco_backend import MujocoBackend

    b = MujocoBackend()
    try:
        b.set_start_pose(float(t_pose[0]), float(t_pose[1]), float(t_pose[2]), float(pusher[0]), float(pusher[1]))
        return b.render_rgb(size, size)
    finally:
        b.close()


def panel(real: np.ndarray, modo: np.ndarray, label_left: str, label_right: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    h = max(real.shape[0], modo.shape[0])
    gap, top = 8, 22
    out = Image.new("RGB", (real.shape[1] + modo.shape[1] + gap, h + top), (255, 255, 255))
    out.paste(Image.fromarray(np.asarray(real, np.uint8)), (0, top))
    out.paste(Image.fromarray(np.asarray(modo, np.uint8)), (real.shape[1] + gap, top))
    d = ImageDraw.Draw(out)
    d.text((4, 4), label_left, fill=(20, 20, 20))
    d.text((real.shape[1] + gap + 4, 4), label_right, fill=(20, 20, 20))
    return np.asarray(out)


def alt_text(frame: int, episode: int, t_modo: np.ndarray, pusher_modo: np.ndarray) -> str:
    return (f"Left: frame {frame} of episode {episode} of the real Push-T dataset (Columbia, Diffusion Policy), "
            f"a red T-shaped block on a table with a robot pusher. Right: Modo's overhead render of the same state, "
            f"the T at x {t_modo[0]:+.3f} m, y {t_modo[1]:+.3f} m, yaw {np.degrees(t_modo[2]):+.0f} degrees and the "
            f"pusher at x {pusher_modo[0]:+.3f} m, y {pusher_modo[1]:+.3f} m; the green T is Modo's goal. The real camera "
            f"looks at the table from the front at an angle, Modo's from straight above, so the two views are rotated "
            f"and foreshortened differently.")


def make(frames_idx: list[int], real_dir: Path, out: Path, min_score: float) -> list[dict[str, Any]]:
    import pandas as pd
    from PIL import Image

    F = np.load(real_dir / "frames.npy", mmap_mode="r")
    T = np.load(real_dir / "t_track.npy")
    data = pd.read_parquet(real_dir / "data.parquet")
    S = np.stack(data["observation.state"])[:, :2]
    ep = data["episode_index"].to_numpy()
    scale = float(np.load(real_dir / "s_h.npy")[0])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in frames_idx:
        if T.shape[1] > 3 and T[k, 3] < min_score:
            raise ValueError(f"frame {k}: T fit score {T[k, 3]:.2f} below {min_score}")
        t_m = np.r_[to_modo(T[k, :2], scale), T[k, 2]]
        p_m = to_modo(S[k], scale)
        img = panel(np.asarray(F[k]), render_modo(t_m, p_m, size=F.shape[1]),
                    "Real (Columbia Push-T)", "Modo render, same state")
        name = f"frame_{k:05d}.png"
        Image.fromarray(img).save(out / name)
        rows.append({"file": name, "frame": int(k), "episode": int(ep[k]), "t_modo": t_m.round(4).tolist(),
                     "pusher_modo": p_m.round(4).tolist(), "alt": alt_text(k, int(ep[k]), t_m, p_m)})
    (out / "gallery.json").write_text(json.dumps({"source": "lerobot/columbia_cairlab_pusht_real",
                                                  "licence": "CC BY 4.0", "images": rows}, indent=1) + "\n")
    return rows


def write_doc(rows: list[dict[str, Any]], doc: Path, image_dir: str) -> None:
    """Replace the block between ``<!-- real-gallery -->`` markers of ``doc`` with the images and their alt text."""
    import re

    block = "".join(f"![{r['alt']}]({image_dir}/{r['file']})\n\n*Frame {r['frame']}, episode {r['episode']}.*\n\n"
                    for r in rows)
    text = doc.read_text(encoding="utf-8")
    pat = re.compile(r"(<!-- real-gallery -->\n)(.*?)(<!-- /real-gallery -->)", re.S)
    if not pat.search(text):
        raise ValueError(f"{doc} has no <!-- real-gallery --> block")
    doc.write_text(pat.sub(lambda m: m.group(1) + block + m.group(3), text), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames", type=int, nargs="+", required=True)
    p.add_argument("--real-dir", type=Path, default=Path(os.environ.get("MODO_REAL_DIR", "runs/real_pusht_lerobot")))
    p.add_argument("--min-score", type=float, default=0.8)
    p.add_argument("--out", type=Path, default=REPO / "docs" / "assets" / "real_gallery")
    p.add_argument("--doc", type=Path, help="docs page whose <!-- real-gallery --> block lists the images")
    a = p.parse_args(argv)
    rows = make(a.frames, a.real_dir, a.out, a.min_score)
    for r in rows:
        print(r["file"], r["alt"][:80])
    if a.doc:
        write_doc(rows, a.doc, os.path.relpath(a.out, a.doc.parent).replace(os.sep, "/"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
