# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""scripts/release.py (issue #450): bumps every version, checks the changelog, builds, and never uploads."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release", ROOT / "scripts" / "release.py")
release = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(release)


def _copy(tmp_path: Path, new: str | None) -> Path:
    tree = tmp_path / "tree"
    shutil.copytree(ROOT, tree, ignore=release.COPY_IGNORE)
    if new:
        log = tree / "docs" / "changelog.md"
        log.write_text(log.read_text(encoding="utf-8").replace("# Changelog\n", f"# Changelog\n\n**{new} (1 Jan 2027)**\n\n- Test entry.\n", 1),
                       encoding="utf-8")
    return tree


def test_every_bump_pattern_matches_the_current_tree(tmp_path):
    tree = _copy(tmp_path, None)
    old = release.current_version(tree)
    changes = release.bump(tree, old, "99.0.0", "2027-01-01")
    assert len(changes) == len(release.BUMPS)
    assert release.current_version(tree) == "99.0.0"
    assert '__version__ = "99.0.0"' in (tree / "modo_sim" / "__init__.py").read_text(encoding="utf-8")
    cff = (tree / "CITATION.cff").read_text(encoding="utf-8")
    assert "version: 99.0.0" in cff and "date-released: 2027-01-01" in cff
    assert '{% set version = "99.0.0" %}' in (tree / "recipe" / "meta.yaml").read_text(encoding="utf-8")


def test_dry_run_leaves_the_checkout_unchanged(tmp_path):
    tree = _copy(tmp_path, "99.0.0")
    before = {p: (tree / p).read_bytes() for p, _, _ in release.BUMPS}
    assert release.prepare("99.0.0", dry_run=True, do_build=False, root=tree, date="2027-01-01") == 0
    assert {p: (tree / p).read_bytes() for p in before} == before


def test_missing_changelog_entry_fails(tmp_path, capsys):
    tree = _copy(tmp_path, None)
    assert release.prepare("99.0.0", dry_run=True, do_build=False, root=tree) == 1
    assert "no entry" in capsys.readouterr().out


def test_bad_or_same_version_refused(tmp_path):
    tree = _copy(tmp_path, None)
    assert release.prepare("v1", dry_run=True, do_build=False, root=tree) == 2
    assert release.prepare(release.current_version(tree), dry_run=True, do_build=False, root=tree) == 2


def test_script_has_no_upload_code():
    text = (ROOT / "scripts" / "release.py").read_text(encoding="utf-8").lower()
    for word in ("twine upload", "git push", "git tag", "upload(", "pypi.org/legacy", "gh release"):
        assert word not in text


@pytest.mark.skipif(os.environ.get("MODO_RELEASE_SMOKE") != "1", reason="slow: builds and installs a wheel "
                    "(set MODO_RELEASE_SMOKE=1; the release-dry-run CI job does)")
def test_full_dry_run_builds_and_smoke_tests(tmp_path):
    tree = _copy(tmp_path, "99.0.0")
    assert release.prepare("99.0.0", dry_run=True, root=tree, date="2027-01-01") == 0
