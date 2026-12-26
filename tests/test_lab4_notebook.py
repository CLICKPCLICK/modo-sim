# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Lab 4 runs top to bottom on CPU with its smoke flag (tiny settings, no download) (issue #130)."""
import os
from pathlib import Path
import re
import subprocess
import sys

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "notebooks" / "modo_lab4_train_a_world_model.ipynb"


def test_no_numbers_or_shell_magics():
    nb = nbformat.read(LAB, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert not re.search(r"^\s*[!%]", cell.source, re.M), "use Python, not notebook magics, so CI can run it"
        else:   # no benchmark numbers in the text (a Spearman or MMRV value, an error in cm or a percentage)
            assert not re.search(r"(Spearman|MMRV|kappa)\s*(of\s*)?[=:]?\s*\d|\d\s*(cm|%)", cell.source), cell.source


def test_lab4_runs_top_to_bottom_in_smoke_mode(tmp_path):
    pytest.importorskip("torch")
    from conftest import rendering_available   # tests/conftest.py

    ok, why = rendering_available()
    if not ok:
        pytest.skip(f"no offscreen OpenGL renderer ({why})")
    nb = nbformat.read(LAB, as_version=4)
    code = "\n\n".join(c.source for c in nb.cells if c.cell_type == "code")
    script = tmp_path / "lab4.py"
    script.write_text(code)
    env = {**os.environ, "MODO_LAB_SMOKE": "1", "MODO_REPO": str(ROOT), "MODO_LAB_DIR": str(tmp_path / "work"),
           "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "passes the check:" in r.stdout          # the 3-step smoke model is not expected to pass
    assert "your world model: Spearman" in r.stdout and "physics oracle: Spearman" in r.stdout
    assert (tmp_path / "work" / "world_model" / "wm.pt").exists()
