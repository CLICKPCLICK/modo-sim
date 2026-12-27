# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The README quickstart is extracted from README.md itself and runs (audit P3-02)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "extract_readme_snippet.py"
_spec = importlib.util.spec_from_file_location("extract_readme_snippet", _PATH)
ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext)


def test_readme_quickstart_runs():
    code = ext.snippet()
    assert "gym.make(\"ModoPushT-v0\"" in code and "PushTExpert" in code
    exec(compile(code, "README quickstart", "exec"), {"__name__": "__main__"})


def test_missing_markers_are_reported(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# no markers here\n")
    with pytest.raises(SystemExit, match="smoke"):
        ext.snippet(readme)
