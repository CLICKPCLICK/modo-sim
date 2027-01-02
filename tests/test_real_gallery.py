# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Real-frame gallery (#422): two-panel images with alt text, from a small fixture of the pipeline's outputs."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "real2sim"))

import gallery  # noqa: E402


@pytest.fixture()
def real_dir(tmp_path):
    n = 4
    np.save(tmp_path / "frames.npy", np.full((n, 48, 64, 3), 200, np.uint8))
    T = np.array([[0.53, 0.0, 0.0, 0.95, 900], [0.56, 0.02, 0.5, 0.9, 900], [0.5, -0.03, -1.0, 0.3, 100],
                  [0.53, 0.0, 0.0, 0.95, 900]])
    np.save(tmp_path / "t_track.npy", T)
    np.save(tmp_path / "s_h.npy", np.array([0.882, 0.03]))
    pd.DataFrame({"observation.state": [np.array([0.45, 0.0])] * n, "episode_index": [0, 0, 1, 1]}).to_parquet(
        tmp_path / "data.parquet")
    return tmp_path


def test_images_and_alt_text(real_dir, tmp_path):
    rows = gallery.make([0, 1], real_dir, tmp_path / "out", min_score=0.8)
    meta = json.loads((tmp_path / "out" / "gallery.json").read_text())
    assert [r["file"] for r in meta["images"]] == ["frame_00000.png", "frame_00001.png"] and meta["licence"] == "CC BY 4.0"
    from PIL import Image

    img = np.asarray(Image.open(tmp_path / "out" / "frame_00001.png"))
    assert img.shape[1] == 64 + 48 + 8 and img.shape[0] == 48 + 22
    expected_alt = "A real Push-T frame appears beside Modo's overhead render of the same state."
    assert all(r["alt"] == expected_alt for r in rows)
    assert np.allclose(rows[0]["t_modo"][:2], [0.0, 0.0])                   # the real centre maps to Modo's origin
    assert np.isclose(rows[0]["pusher_modo"][0], (0.45 - 0.53) / 0.882, atol=1e-3)


def test_refuses_badly_tracked_frames(real_dir, tmp_path):
    with pytest.raises(ValueError, match="fit score"):
        gallery.make([2], real_dir, tmp_path / "out", min_score=0.8)


def test_doc_block(real_dir, tmp_path):
    rows = gallery.make([0], real_dir, tmp_path / "img", min_score=0.8)
    doc = tmp_path / "page.md"
    doc.write_text("intro\n\n<!-- real-gallery -->\nold\n<!-- /real-gallery -->\n")
    gallery.write_doc(rows, doc, "img")
    text = doc.read_text()
    assert "old" not in text and "](img/frame_00000.png)" in text and rows[0]["alt"] in text
