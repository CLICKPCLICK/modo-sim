# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Public API (issue #487): the snapshot matches the code, changes need a changelog entry, deprecation helpers warn."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import types
import warnings

import pytest

from modo_sim.deprecation import deprecated, deprecation_message, moved_attributes, warn_deprecated

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("public_api", ROOT / "scripts" / "public_api.py")
assert _spec is not None and _spec.loader is not None
api = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(api)


def test_snapshot_matches_the_code():
    assert api.SNAPSHOT.read_text(encoding="utf-8") == api.render(), (
        "The public API changed: if deliberate, run python scripts/public_api.py --write and add a changelog entry "
        "(see docs/api.md)")


def test_every_public_module_has_all_and_it_is_complete():
    for name in api.PUBLIC_MODULES:
        mod = __import__(name, fromlist=["__all__"])
        assert len(set(mod.__all__)) == len(mod.__all__), f"{name}.__all__ has duplicates"
        assert all(hasattr(mod, n) for n in mod.__all__), name


def test_a_change_is_detected(monkeypatch):
    fake = types.ModuleType("fake_public")
    fake.__all__ = ["f"]
    fake.f = lambda a, b=1: None
    monkeypatch.setitem(sys.modules, "fake_public", fake)
    monkeypatch.setattr(api, "PUBLIC_MODULES", ("fake_public",))
    before = api.surface()
    fake.f = lambda a, b=2: None             # a changed default
    assert api.surface() != before
    fake.__all__ = ["f", "g"]
    with pytest.raises(SystemExit, match="does not define"):
        api.surface()


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@example.com", "PATH": __import__("os").environ["PATH"]})


def test_require_changelog(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    (repo / "docs" / "api-surface.json").write_text("{}\n")
    (repo / "docs" / "changelog.md").write_text("# Changelog\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "branch", "base")
    monkeypatch.setattr(api, "ROOT", repo)
    assert api.main(["--require-changelog", "base"]) == 0                 # nothing changed
    (repo / "docs" / "api-surface.json").write_text('{"x": 1}\n')
    _git(repo, "commit", "-q", "-am", "api change")
    assert api.main(["--require-changelog", "base"]) == 1                 # API changed, no changelog
    (repo / "docs" / "changelog.md").write_text("# Changelog\n- x added\n")
    _git(repo, "commit", "-q", "-am", "changelog")
    assert api.main(["--require-changelog", "base"]) == 0


def test_deprecated_function_and_class():
    @deprecated(since="0.9.0", new="new_f", removal="0.11.0")
    def old_f(x):
        return x + 1

    with pytest.warns(DeprecationWarning, match=r"old_f is deprecated since modo-sim 0.9.0; use new_f instead\. "
                                                r"It will be removed in modo-sim 0.11.0"):
        assert old_f(1) == 2
    assert old_f.__name__ == "old_f" and "0.9.0" in old_f.__deprecated__

    @deprecated(since="0.9.0")
    class Old:
        def __init__(self, v):
            self.v = v

    with pytest.warns(DeprecationWarning, match="Old is deprecated since modo-sim 0.9.0$"):
        assert Old(3).v == 3


def test_warning_points_at_the_caller():
    def api_function():
        warn_deprecated("api_function", since="0.9.0")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        api_function()
    assert w[0].filename == __file__ and w[0].category is DeprecationWarning


def test_moved_attributes():
    getattr_ = moved_attributes("modo_sim.oldplace", {"mmrv": "modo_sim.bench.metrics.mmrv"}, since="0.9.0")
    with pytest.warns(DeprecationWarning, match="modo_sim.oldplace.mmrv is deprecated .* use modo_sim.bench.metrics.mmrv"):
        from modo_sim.bench.metrics import mmrv
        assert getattr_("mmrv") is mmrv
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        getattr_("nope")


def test_message_without_optional_parts():
    assert deprecation_message("x", since="1.0") == "x is deprecated since modo-sim 1.0"
