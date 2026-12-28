# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check that the version, title, licence and DOIs agree everywhere Modo is cited (issue #460).

    python scripts/check_citation.py      # exit 1 and list every mismatch

``CITATION.cff`` is the reference. It is compared with: the version in ``pyproject.toml`` and
``modo_sim.__version__``; the BibTeX, APA and plain-text citations in ``README.md`` and ``docs/cite.md``; the
licence in ``pyproject.toml`` and the Hugging Face cards under ``cards/``; and every Zenodo DOI written anywhere
in the docs, cards and top-level Markdown files, which must be one of the DOIs ``CITATION.cff`` lists. A citation
(BibTeX ``doi``, a card's citation line, the README badge) must use the concept DOI, which always resolves to the
latest version; a DOI written next to a version number (``v0.9.0 ... 10.5281/zenodo.N``) must be that version's
DOI. PyPI and the Hugging Face Hub take their metadata from these files at release time, so they are checked
through them.

Uses only the standard library. Runs in the ``citation`` CI job; ``tests/test_check_citation.py`` checks it on
the repository and on deliberately wrong copies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DOI = re.compile(r"10\.5281/zenodo\.(\d+)")
VERSION_THEN_DOI = re.compile(r"\bv(\d+\.\d+\.\d+)\b[^\n]{0,40}?10\.5281/zenodo\.(\d+)")
SCANNED = ("README.md", "DATA_PROVENANCE.md", "SECURITY.md", "CONTRIBUTING.md", "GOVERNANCE.md")


@dataclass
class Citation:
    version: str
    title: str
    licence: str
    concept_doi: str
    version_dois: dict[str, str] = field(default_factory=dict)   # "0.9.0" -> "10.5281/zenodo.N"

    @property
    def all_dois(self) -> set[str]:
        return {self.concept_doi, *self.version_dois.values()}


def _field(text: str, key: str) -> str:
    m = re.search(rf"^{key}:\s*(.+)$", text, re.MULTILINE)
    if not m:
        raise SystemExit(f"CITATION.cff has no {key}")
    return m.group(1).strip().strip('"')


def read_cff(root: Path = ROOT) -> Citation:
    """The fields this check needs from CITATION.cff (a small reader: the file is flat YAML)."""
    text = (root / "CITATION.cff").read_text(encoding="utf-8")
    cit = Citation(version=_field(text, "version"), title=_field(text, "title"), licence=_field(text, "license"),
                   concept_doi=_field(text, "doi"))
    for value, desc in re.findall(r"-\s*type:\s*doi\s*\n\s*value:\s*(\S+)\s*\n\s*description:\s*\"?([^\"\n]+)",
                                  text):
        m = re.search(r"v(\d+\.\d+\.\d+)", desc)
        if m:
            cit.version_dois[m.group(1)] = value
    return cit


def _pyproject(root: Path) -> dict[str, str]:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    out = {}
    for key in ("version", "license"):
        m = re.search(rf'^{key}\s*=\s*"([^"]+)"', text, re.MULTILINE)
        if m:
            out[key] = m.group(1)
    return out


def _package_version(root: Path) -> str | None:
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', (root / "modo_sim" / "__init__.py").read_text(encoding="utf-8"),
                  re.MULTILINE)
    return m.group(1) if m else None


def _scanned_files(root: Path) -> list[Path]:
    files = [root / f for f in SCANNED if (root / f).is_file()]
    files += sorted((root / "docs").rglob("*.md")) + sorted((root / "cards").glob("*.md"))
    return files


def check(root: Path = ROOT) -> list[str]:
    cit = read_cff(root)
    problems: list[str] = []

    def rel(p: Path) -> str:
        return p.relative_to(root).as_posix()

    # versions and licence
    py = _pyproject(root)
    if py.get("version") != cit.version:
        problems.append(f"pyproject.toml: version {py.get('version')} differs from CITATION.cff {cit.version}")
    if _package_version(root) != cit.version:
        problems.append(f"modo_sim/__init__.py: __version__ {_package_version(root)} differs from CITATION.cff "
                        f"{cit.version}")
    if py.get("license", "").lower() != cit.licence.lower():
        problems.append(f"pyproject.toml: license {py.get('license')} differs from CITATION.cff {cit.licence}")
    if cit.concept_doi in cit.version_dois.values():
        problems.append("CITATION.cff: the top-level doi must be the concept DOI, not a version DOI")

    # the citation blocks
    for name in ("README.md", "docs/cite.md"):
        p = root / name
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        blocks = list(re.finditer(r"@software\{.*?\n\s*\}[ \t]*$", text, re.DOTALL | re.MULTILINE))
        if not blocks:
            problems.append(f"{name}: no BibTeX @software entry found")
        for m in blocks:
            block = m.group(0)
            for key, want in (("version", cit.version), ("title", cit.title), ("doi", cit.concept_doi)):
                got = re.search(rf"\b{key}\s*=\s*\{{(.+?)\}}", block)
                if not got or got.group(1).strip() != want:
                    problems.append(f"{name}: BibTeX {key} is {got.group(1).strip() if got else 'missing'}, "
                                    f"expected {want}")
        for m in re.finditer(r"\(Version (\d+\.\d+\.\d+)\)|Version (\d+\.\d+\.\d+), \d{4}", text):
            v = m.group(1) or m.group(2)
            if v != cit.version:
                problems.append(f"{name}: citation text says Version {v}, expected {cit.version}")

    # every DOI written anywhere
    for p in _scanned_files(root):
        text = p.read_text(encoding="utf-8")
        for n in sorted(set(DOI.findall(text))):
            doi = f"10.5281/zenodo.{n}"
            if doi not in cit.all_dois:
                problems.append(f"{rel(p)}: DOI {doi} is not listed in CITATION.cff")
        for v, n in VERSION_THEN_DOI.findall(text):
            doi = f"10.5281/zenodo.{n}"
            want = cit.version_dois.get(v)
            if want is not None and doi != want and doi != cit.concept_doi:
                problems.append(f"{rel(p)}: v{v} is written next to {doi}, but its DOI is {want}")
        if p.parent.name == "cards":
            lic = re.search(r"^license:\s*(\S+)", text, re.MULTILINE)
            if not lic or lic.group(1).lower() != cit.licence.lower():
                problems.append(f"{rel(p)}: license {lic.group(1) if lic else 'missing'} differs from CITATION.cff "
                                f"{cit.licence}")
            for line in text.splitlines():
                if re.search(r"citation|cite", line, re.IGNORECASE) or line.startswith("Priyanshu Yadav."):
                    for n in DOI.findall(line):
                        if f"10.5281/zenodo.{n}" != cit.concept_doi:
                            problems.append(f"{rel(p)}: citation uses DOI 10.5281/zenodo.{n}; cite the concept DOI "
                                            f"{cit.concept_doi}, which always resolves to the latest version")
    badge = re.search(r"https://doi\.org/(10\.5281/zenodo\.\d+)\"><img alt=\"DOI\"",
                      (root / "README.md").read_text(encoding="utf-8")) if (root / "README.md").is_file() else None
    if badge and badge.group(1) != cit.concept_doi:
        problems.append(f"README.md: the DOI badge links {badge.group(1)}, expected the concept DOI {cit.concept_doi}")
    if cit.version not in cit.version_dois:
        print(f"note: CITATION.cff lists no DOI for v{cit.version} yet (Zenodo mints it at release)", file=sys.stderr)
    return problems


def main(argv: list[str] | None = None) -> int:
    problems = check()
    for p in problems:
        print(p)
    cit = read_cff()
    print(f"{len(problems)} citation problem(s); version {cit.version}, concept DOI {cit.concept_doi}, "
          f"{len(cit.version_dois)} version DOIs")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
