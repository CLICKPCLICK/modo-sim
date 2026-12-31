# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""examples/task_gallery.py writes one small PNG per registered task, headless (issue #172)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("task_gallery", Path(__file__).parents[1] / "examples/task_gallery.py")
tg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tg)


def test_one_png_per_task(tmp_path):
    written = tg.main(["--out", str(tmp_path), "--size", "64"])
    ids = tg.task_ids()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{i}.png" for i in ids)
    assert len(written) == len(ids) and all(p.read_bytes()[:4] == b"\x89PNG" for p in written)


def test_committed_gallery_is_complete_and_small():
    d = Path(__file__).parents[1] / "docs/assets/tasks"
    assert sorted(p.stem for p in d.glob("*.png")) == sorted(tg.task_ids())
    assert all(p.stat().st_size < 100 * 1024 for p in d.glob("*.png"))
