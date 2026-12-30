# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The 15-minute tutorial (issue #446): runs top to bottom on CPU and its markdown copy matches the notebook."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "modo_tutorial_score_your_world_model.ipynb"
MD = ROOT / "docs" / "tutorials" / "score-your-world-model.md"


def _cells():
    return nbformat.read(NB, as_version=4).cells


def test_markdown_copy_matches_the_notebook():
    text = MD.read_text(encoding="utf-8")
    for cell in _cells():
        src = cell.source if cell.cell_type == "markdown" else "```python\n" + cell.source + "\n```"
        assert src in text, f"docs copy differs from the notebook at: {cell.source[:60]!r}"


def test_no_shell_magics_so_ci_can_run_it():
    for cell in _cells():
        if cell.cell_type == "code":
            assert not re.search(r"^\s*[!%]", cell.source, re.M)


def test_linked_from_readme():
    assert "docs/tutorials/score-your-world-model.md" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_tutorial_runs_top_to_bottom(tmp_path):
    from conftest import rendering_available   # tests/conftest.py

    ok, why = rendering_available()
    if not ok:
        pytest.skip(f"no offscreen OpenGL renderer ({why})")
    script = tmp_path / "tutorial.py"
    script.write_text("\n\n".join(c.source for c in _cells() if c.cell_type == "code"))
    env = {**os.environ, "MODO_TUTORIAL_SMOKE": "1", "MODO_TUTORIAL_DIR": str(tmp_path / "work"),
           "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "verify exit code: 0" in r.stdout
    assert (tmp_path / "work" / "result_tutorial_drag.json").exists()
