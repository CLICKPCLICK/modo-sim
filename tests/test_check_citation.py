# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Citation and DOI consistency (issue #460): the repository passes, deliberately wrong copies fail."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_citation", ROOT / "scripts" / "check_citation.py")
assert _spec is not None and _spec.loader is not None
cc = importlib.util.module_from_spec(_spec)
sys.modules["check_citation"] = cc   # dataclasses look the module up by name
_spec.loader.exec_module(cc)


@pytest.fixture
def repo(tmp_path):
    """A copy of the files the check reads."""
    for name in ("CITATION.cff", "pyproject.toml", "README.md", *cc.SCANNED):
        if (ROOT / name).is_file():
            shutil.copy(ROOT / name, tmp_path / name)
    (tmp_path / "modo_sim").mkdir()
    shutil.copy(ROOT / "modo_sim" / "__init__.py", tmp_path / "modo_sim" / "__init__.py")
    shutil.copytree(ROOT / "docs", tmp_path / "docs", ignore=shutil.ignore_patterns("assets", "demo", "*.json",
                                                                                    "*.png", "*.gif", "*.mp4"))
    shutil.copytree(ROOT / "cards", tmp_path / "cards")
    return tmp_path


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, (path, old)
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def test_repository_is_consistent(capsys):
    assert cc.check() == []
    assert cc.main([]) == 0
    assert "0 citation problem(s)" in capsys.readouterr().out


def test_reads_citation_cff():
    cit = cc.read_cff()
    assert cit.concept_doi not in cit.version_dois.values()
    # the current version's DOI is added after Zenodo mints it at release; until then only older versions have one
    assert cit.version in cit.version_dois or cit.version_dois
    assert all(d.startswith("10.5281/zenodo.") for d in cit.all_dois)


def test_mismatched_version_is_found(repo):
    v = cc.read_cff(repo).version
    _edit(repo / "pyproject.toml", f'version = "{v}"', 'version = "9.9.9"')
    _edit(repo / "README.md", f"version = {{{v}}}", "version = {0.1.0}")
    problems = cc.check(repo)
    assert any("pyproject.toml: version 9.9.9" in p for p in problems)
    assert any("README.md: BibTeX version is 0.1.0" in p for p in problems)


def test_wrong_dois_are_found(repo):
    cit = cc.read_cff(repo)
    _edit(repo / "docs" / "cite.md", f"doi     = {{{cit.concept_doi}}}", "doi     = {10.5281/zenodo.1}")
    (repo / "docs" / "extra.md").write_text("See https://doi.org/10.5281/zenodo.123456 for the data.\n")
    old = cit.version_dois["0.8.0"]
    _edit(repo / "docs" / "cite.md", f"v0.8.0: [{old}]", f"v0.8.0: [{cit.version_dois['0.7.0']}]")
    problems = "\n".join(cc.check(repo))
    assert "docs/cite.md: BibTeX doi is 10.5281/zenodo.1" in problems
    assert "docs/extra.md: DOI 10.5281/zenodo.123456 is not listed in CITATION.cff" in problems
    assert f"docs/cite.md: v0.8.0 is written next to {cit.version_dois['0.7.0']}" in problems


def test_card_citing_a_version_doi_and_wrong_licence(repo):
    cit = cc.read_cff(repo)
    card = repo / "cards" / "modo-pushl.md"
    _edit(card, f"Citation: DOI {cit.concept_doi}", f"Citation: DOI {cit.version_dois['0.4.0']}")
    _edit(card, "license: apache-2.0", "license: mit")
    problems = "\n".join(cc.check(repo))
    assert "cards/modo-pushl.md: citation uses DOI" in problems and "concept DOI" in problems
    assert "cards/modo-pushl.md: license mit differs" in problems


def test_badge_and_package_version(repo):
    cit = cc.read_cff(repo)
    _edit(repo / "README.md", f'href="https://doi.org/{cit.concept_doi}"><img alt="DOI"',
          f'href="https://doi.org/{cit.version_dois["0.9.0"]}"><img alt="DOI"')
    _edit(repo / "modo_sim" / "__init__.py", f'__version__ = "{cit.version}"', '__version__ = "0.0.1"')
    problems = "\n".join(cc.check(repo))
    assert "README.md: the DOI badge links" in problems and "__version__ 0.0.1" in problems


def test_missing_bibtex_entry_is_reported(repo):
    text = (repo / "docs" / "cite.md").read_text(encoding="utf-8")
    (repo / "docs" / "cite.md").write_text(text.replace("@software{", "@misc{"), encoding="utf-8")
    assert any("docs/cite.md: no BibTeX @software entry found" in p for p in cc.check(repo))
