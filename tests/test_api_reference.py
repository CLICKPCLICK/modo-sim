# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The generated API reference is up to date and every public name has a docstring (issue #445)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_api_reference_is_current_and_documented():
    r = subprocess.run([sys.executable, "scripts/make_api_reference.py", "--check"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_missing_docstring_is_reported(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_api_reference as m

    def undocumented():
        pass

    monkeypatch.setattr(m, "public_names", lambda: [("modo_sim.fake", "undocumented", undocumented)])
    assert m.missing_docstrings() == ["modo_sim.fake.undocumented"]


def test_page_links_only_to_existing_docs():
    page = (ROOT / "docs" / "reference" / "api.md").read_text(encoding="utf-8")
    assert "](../api.md)" in page and (ROOT / "docs" / "api.md").exists()
