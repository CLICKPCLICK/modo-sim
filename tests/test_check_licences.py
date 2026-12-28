# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Licence audit (issue #495): scripts/check_licences.py passes here and flags what it should."""

from __future__ import annotations

from email.message import Message
import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_licences", ROOT / "scripts" / "check_licences.py")
assert _spec is not None and _spec.loader is not None
cl = importlib.util.module_from_spec(_spec)
sys.modules["check_licences"] = cl   # dataclasses look the module up by name
_spec.loader.exec_module(cl)


def test_this_environment_passes(capsys):
    assert cl.main([]) == 0
    out = capsys.readouterr()
    assert "| mujoco |" in out.out and "| gymnasium |" in out.out and "0 flagged" in out.err
    assert "modo_sim/physics/assets/so_arm100" in out.out


@pytest.mark.parametrize("text,expr,ok", [
    ("MIT", "MIT", True), ("MIT License", "MIT", True), ("Apache Software License", "Apache-2.0", True),
    ("3-Clause BSD License", "BSD-3-Clause", True), ("Apache-2.0 OR BSD-2-Clause", "Apache-2.0 OR BSD-2-Clause", True),
    ("(MIT OR Apache-2.0) AND Zlib", "(MIT OR Apache-2.0) AND Zlib", True),
    ("Apache-2.0 WITH LLVM-exception", "Apache-2.0 WITH LLVM-exception", True),
    ("OLDAP-2.8", "OLDAP-2.8", True),  # lmdb (trifinger extra)
    ("GPL-3.0-only", "GPL-3.0-only", False), ("AGPL-3.0-or-later", "AGPL-3.0-or-later", False),
    ("LGPL-2.1-only OR MIT", "LGPL-2.1-only OR MIT", True), ("MIT AND GPL-2.0-only", "MIT AND GPL-2.0-only", False),
    ("Some custom licence text, all rights reserved", None, None), ("UNKNOWN", None, None), ("", None, None),
])
def test_spdx_and_acceptance(text, expr, ok):
    assert cl.spdx(text) == expr
    if expr is not None:
        assert cl.accepted(expr) is ok


class FakeDist:
    def __init__(self, version="1.0", **fields):
        self.version = version
        self.metadata = Message()
        for k, v in fields.items():
            for item in v if isinstance(v, list) else [v]:
                self.metadata[k.replace("_", "-")] = item


def test_dependencies_are_flagged_or_accepted(monkeypatch):
    dists = {
        "ok-expr": FakeDist(License_Expression="MIT"),
        "ok-field": FakeDist(License="BSD"),
        "ok-classifier": FakeDist(Classifier=["License :: OSI Approved :: Apache Software License"]),
        "gpl": FakeDist(License_Expression="GPL-3.0-or-later"),
        "nothing": FakeDist(),
        "reviewed": FakeDist(Classifier=["License :: Other/Proprietary License"]),
    }
    monkeypatch.setattr(cl, "REVIEWED", {"reviewed": ("custom", "checked by hand")})
    rows = {r.name: r for r in cl.check_dependencies(dists)}
    assert rows["ok-expr"].ok and rows["ok-field"].ok and rows["ok-classifier"].licence == "Apache-2.0"
    assert not rows["gpl"].ok and "not a permissive" in rows["gpl"].note
    assert not rows["nothing"].ok and rows["nothing"].licence is None
    assert rows["reviewed"].ok and "checked by hand" in rows["reviewed"].note
    text = cl.report(list(rows.values()), ["train"], [])
    assert "| gpl | 1.0 | GPL-3.0-or-later | License-Expression | **FLAGGED** (not a permissive licence) |" in text


def test_bundled_assets(tmp_path, monkeypatch):
    (tmp_path / "modo_sim" / "assets" / "arm").mkdir(parents=True)
    monkeypatch.setattr(cl, "BUNDLED", {"modo_sim/assets/arm": ("Apache-2.0", "LICENSE", "somewhere")})
    assert "licence file LICENSE is missing" in cl.check_bundled(tmp_path)[0]
    (tmp_path / "modo_sim" / "assets" / "arm" / "LICENSE").write_text("Apache License")
    assert cl.check_bundled(tmp_path) == []
    (tmp_path / "modo_sim" / "assets" / "new").mkdir()
    (tmp_path / "modo_sim" / "assets" / "new" / "LICENSE.txt").write_text("someone else's licence")
    found = cl.check_bundled(tmp_path)
    assert len(found) == 1 and "not listed in BUNDLED" in found[0]


def test_runtime_dependencies_follow_requirements():
    dists, extras = cl.runtime_distributions()
    assert {"gymnasium", "mujoco", "numpy", "pillow"} <= set(dists)
    assert "pytest" not in dists and "dev" not in extras    # test tools are not runtime dependencies
