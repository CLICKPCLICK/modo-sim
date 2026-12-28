# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Core install and optional extras (issue #443): the core imports no optional package, and the checker, the
doctor and the docs table cover every extra in pyproject.toml."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_extras", ROOT / "scripts" / "check_extras.py")
assert _spec is not None and _spec.loader is not None
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)

if sys.version_info < (3, 11):
    pytest.importorskip("tomli")


def test_core_modules_import_no_optional_package():
    """In a fresh interpreter, so modules imported by other tests do not count."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_extras.py"), "--core"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr


def test_every_distribution_has_an_import_name():
    dists = set(ce.core_dependencies()) | {d for ds in ce.extras().values() for d in ds}
    missing = sorted(dists - set(ce.IMPORT_NAME))
    assert not missing, f"add these to IMPORT_NAME in scripts/check_extras.py: {missing}"


def test_heavy_list_covers_every_extra_package():
    """A package that only an extra installs must be on the list the core check watches."""
    core = set(ce.core_dependencies())
    only_extra = {ce.IMPORT_NAME[d] for ds in ce.extras().values() for d in ds if d not in core}
    assert only_extra <= set(ce.HEAVY), sorted(only_extra - set(ce.HEAVY))


def test_ci_runs_every_extra():
    workflow = (ROOT / ".github" / "workflows" / "extras.yml").read_text(encoding="utf-8")
    line = next(ln for ln in workflow.splitlines() if ln.strip().startswith("extra: ["))
    listed = {x.strip() for x in line.split("[", 1)[1].rstrip("]").split(",")}
    assert listed == set(ce.extras())


def test_docs_table_lists_every_extra():
    page = (ROOT / "docs" / "getting-started.md").read_text(encoding="utf-8")
    for name in ce.extras():
        assert f"| `{name}` |" in page, f"docs/getting-started.md: add the {name} extra to the table"


def test_doctor_names_the_extra_of_every_optional_package():
    from modo_sim.doctor import OPTIONAL

    extras = ce.extras()
    for module, (extra, _) in OPTIONAL.items():
        dists = [d for d in extras[extra] if ce.IMPORT_NAME[d] == module]
        assert dists, f"modo_sim.doctor says {module} comes with [{extra}], but pyproject.toml disagrees"
    for extra in ("train", "onnx", "mjx", "trifinger"):
        for d in extras[extra]:
            assert ce.IMPORT_NAME[d] in OPTIONAL, f"modo-eval doctor does not check {d} ([{extra}])"


def test_pins_and_extra_check(monkeypatch):
    assert ce.pins()["bench"] == {"mujoco": "4.2.0"}
    monkeypatch.setattr(ce, "extras", lambda: {"fake": ["mujoco"]})
    monkeypatch.setattr(ce, "pins", lambda: {"fake": {"mujoco": "0.0.1"}})
    problems = ce.check_extra("fake")
    assert len(problems) == 1 and "pins 0.0.1" in problems[0]
    monkeypatch.setattr(ce, "extras", lambda: {"fake": ["no-such-dist"]})
    monkeypatch.setitem(ce.IMPORT_NAME, "no-such-dist", "no_such_module_xyz")
    assert "failed" in ce.check_extra("fake")[0]
