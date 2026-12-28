# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Licence report for modo-sim's runtime dependencies and bundled third-party assets (issue #495).

    python scripts/check_licences.py                 # report for the installed dependencies; exit 1 on a problem
    python scripts/check_licences.py --out report.md # also write the report as Markdown

Dependencies: every distribution that ``modo-sim`` needs at run time in this environment, transitively (its core
requirements and the requirements of its extras that are installed), with the licence read from the installed
package metadata (``License-Expression``, else ``License``, else the licence classifiers). A licence is accepted
when every part of it is in ``PERMISSIVE`` (an ``OR`` choice needs one accepted part). Copyleft or unrecognised
licences fail the check unless the distribution is in ``REVIEWED`` with the reason it is acceptable.

Bundled assets: folders of third-party files shipped inside the package, from ``BUNDLED``. Each must hold its
licence file, and a licence file anywhere under ``modo_sim/`` that is not listed fails the check, so a new
third-party asset cannot be added without an entry. Datasets used by the research code are not bundled; their
sources and licences are in DATA_PROVENANCE.md.

CI runs this script for the core install and for every extra (``.github/workflows/extras.yml``);
``tests/test_check_licences.py`` runs it on the test environment.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.metadata as md
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

# SPDX identifiers accepted for a dependency of an Apache-2.0 package (permissive, or weak copyleft used unmodified)
PERMISSIVE = {
    "MIT", "MIT-CMU", "BSD", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "Apache-2.0", "LLVM-exception", "ISC", "Zlib",
    "BSL-1.0", "PSF-2.0", "Python-2.0", "CC0-1.0", "Unlicense", "HPND", "MPL-2.0",
    "OLDAP-2.8",  # OpenLDAP Public License 2.8 (BSD-style, OSI approved): lmdb, in the trifinger extra
}
# free-text licence fields and classifiers -> SPDX
ALIASES = {
    "mit": "MIT", "mit license": "MIT", "the mit license": "MIT", "mit-cmu": "MIT-CMU",
    "bsd": "BSD", "bsd license": "BSD", "new bsd": "BSD-3-Clause", "new bsd license": "BSD-3-Clause",
    "3-clause bsd license": "BSD-3-Clause", "bsd 3-clause": "BSD-3-Clause", "bsd-3-clause": "BSD-3-Clause",
    "bsd 2-clause": "BSD-2-Clause", "bsd-2-clause": "BSD-2-Clause",
    "apache 2.0": "Apache-2.0", "apache-2.0": "Apache-2.0", "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0", "apache software license": "Apache-2.0", "apache 2": "Apache-2.0",
    "isc": "ISC", "isc license": "ISC", "isc license (iscl)": "ISC",
    "python software foundation license": "PSF-2.0", "psf": "PSF-2.0", "psf-2.0": "PSF-2.0",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0", "mpl-2.0": "MPL-2.0", "mpl 2.0": "MPL-2.0",
    "the unlicense (unlicense)": "Unlicense", "unlicense": "Unlicense", "zlib": "Zlib",
    "historical permission notice and disclaimer (hpnd)": "HPND", "cmu license (mit-cmu)": "MIT-CMU",
}
# distribution -> (licence, why it is acceptable); for licences outside PERMISSIVE or missing from the metadata
REVIEWED: dict[str, tuple[str, str]] = {}
# folder of bundled third-party files -> (licence, licence file in that folder, source)
BUNDLED: dict[str, tuple[str, str, str]] = {
    "modo_sim/physics/assets/so_arm100": (
        "Apache-2.0", "LICENSE",
        "SO-ARM100 MJCF and visual meshes from MuJoCo Menagerie (trs_so_arm100), The Robot Studio; see README.md"),
}
LICENSE_FILE = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE)(\.[a-z]+)?$", re.IGNORECASE)


def norm_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


SPDX_EXPR = re.compile(r"\(?[A-Za-z0-9.+-]+\)?(\s+(AND|OR|WITH)\s+\(?[A-Za-z0-9.+-]+\)?)*")


def spdx(text: str) -> str | None:
    """An SPDX expression from a licence field: a known name via ``ALIASES``, an expression as it is, else None."""
    t = " ".join(text.split())
    if t.lower() in ALIASES:
        return ALIASES[t.lower()]
    if t and t.lower() not in ("unknown", "none") and SPDX_EXPR.fullmatch(t):
        return t
    return None


def accepted(expr: str) -> bool:
    """Whether an SPDX expression is acceptable: each AND-part accepted, an OR-group needs one accepted member."""
    expr = expr.replace("(", " ").replace(")", " ")
    for part in re.split(r"\s+AND\s+", expr):
        options = [o.strip() for o in re.split(r"\s+OR\s+", part)]
        if not any(all(x in PERMISSIVE for x in re.split(r"\s+WITH\s+", o)) for o in options):
            return False
    return True


def licence_of(dist: md.Distribution) -> tuple[str | None, str]:
    """``(SPDX expression or None, where it came from)``."""
    m = dist.metadata
    if m.get("License-Expression"):
        return spdx(m["License-Expression"]) or m["License-Expression"], "License-Expression"
    if m.get("License") and spdx(m["License"]):
        return spdx(m["License"]), "License"
    classifiers = [c.split("::")[-1].strip() for c in (m.get_all("Classifier") or []) if c.startswith("License ::")]
    mapped = [ALIASES.get(c.lower()) for c in classifiers]
    if mapped and all(mapped):
        return " AND ".join(sorted(set(x for x in mapped if x))), "classifier"
    from_file = licence_from_files(dist)
    if from_file:
        return from_file, "licence file"
    return None, "none"


# a licence file whose text has all the phrases of one entry is that licence
LICENCE_TEXTS = (
    ("Apache-2.0", ("Apache License", "Version 2.0")),
    ("MIT", ("Permission is hereby granted, free of charge", "THE SOFTWARE IS PROVIDED \"AS IS\"")),
    ("BSD-3-Clause", ("Redistribution and use in source and binary forms", "Neither the name")),
    ("BSD-2-Clause", ("Redistribution and use in source and binary forms",)),
)


def licence_from_files(dist: md.Distribution) -> str | None:
    """The licence named by the distribution's own licence files: those in its ``.dist-info`` folder (where
    ``License-File`` entries are installed), not licence files of code it vendors."""
    texts = []
    for f in getattr(dist, "files", None) or []:
        parts = Path(str(f)).parts
        in_dist_info = len(parts) > 1 and parts[0].endswith(".dist-info")
        name = Path(str(f)).name
        if (in_dist_info or len(parts) == 1) and (LICENSE_FILE.match(name) or
                                                    name.lower().startswith(("license", "licence"))):
            try:
                texts.append(Path(str(dist.locate_file(f))).read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
    found = set()
    for text in texts:
        head = text[:400].upper()   # a GNU licence names itself in its heading
        if any(g in head for g in ("GNU GENERAL PUBLIC LICENSE", "GNU LESSER GENERAL PUBLIC LICENSE",
                                   "GNU AFFERO GENERAL PUBLIC LICENSE", "GNU LIBRARY GENERAL PUBLIC LICENSE")):
            found.add("LicenseRef-GNU-copyleft")   # never accepted: needs a reviewed entry
            continue
        hits = {lic for lic, phrases in LICENCE_TEXTS if all(p.lower() in text.lower() for p in phrases)}
        if "BSD-3-Clause" in hits:   # the BSD-2-Clause phrases are part of every BSD-3-Clause text
            hits.discard("BSD-2-Clause")
        found |= hits   # a file can hold several licences (for example of bundled libraries): report all
    return " AND ".join(sorted(found)) if found else None


@dataclass
class Row:
    name: str
    version: str
    licence: str | None
    source: str
    ok: bool
    note: str = ""


def _requirements(dist: md.Distribution, extras: set[str]):
    from packaging.requirements import Requirement

    for raw in dist.requires or []:
        req = Requirement(raw)
        env_extras = extras | {""}
        if req.marker is not None and not any(req.marker.evaluate({"extra": e}) for e in env_extras):
            continue
        yield req


def runtime_distributions(root: str = "modo-sim") -> tuple[dict[str, md.Distribution], list[str]]:
    """Installed runtime dependencies of ``root`` (transitively), with the extras of ``root`` that are installed."""
    top = md.distribution(root)
    installed_extras = set()
    for raw in top.requires or []:
        m = re.search(r'extra\s*==\s*"([^"]+)"', raw)
        if m:
            from packaging.requirements import Requirement

            try:
                md.distribution(Requirement(raw).name)
                installed_extras.add(m.group(1))
            except md.PackageNotFoundError:
                pass
    # an extra counts as installed only if all of its requirements are
    for raw in top.requires or []:
        m = re.search(r'extra\s*==\s*"([^"]+)"', raw)
        if m and m.group(1) in installed_extras:
            from packaging.requirements import Requirement

            try:
                md.distribution(Requirement(raw).name)
            except md.PackageNotFoundError:
                installed_extras.discard(m.group(1))
    installed_extras.discard("dev")   # test tools are not runtime dependencies
    seen: dict[str, md.Distribution] = {}
    stack: list[tuple[md.Distribution, set[str]]] = [(top, installed_extras)]
    while stack:
        dist, extras = stack.pop()
        for req in _requirements(dist, extras):
            key = norm_name(req.name)
            if key in seen:
                continue
            try:
                dep = md.distribution(req.name)
            except md.PackageNotFoundError:
                continue   # an optional requirement that is not installed
            seen[key] = dep
            stack.append((dep, set(req.extras)))
    return dict(sorted(seen.items())), sorted(installed_extras)


def check_dependencies(dists: dict[str, md.Distribution]) -> list[Row]:
    rows = []
    for key, dist in dists.items():
        lic, source = licence_of(dist)
        if key in REVIEWED:
            rlic, why = REVIEWED[key]
            rows.append(Row(key, dist.version, lic or rlic, source, True, f"reviewed: {why}"))
        elif lic is None:
            rows.append(Row(key, dist.version, None, source, False, "no licence in the package metadata"))
        else:
            ok = accepted(lic)
            rows.append(Row(key, dist.version, lic, source, ok, "" if ok else "not a permissive licence"))
    return rows


def check_bundled(root: Path = ROOT) -> list[str]:
    """Problems with bundled third-party assets."""
    problems = []
    for folder, (lic, lic_file, _) in BUNDLED.items():
        if not (root / folder / lic_file).is_file():
            problems.append(f"{folder}: licence file {lic_file} is missing")
        if not accepted(lic):
            problems.append(f"{folder}: {lic} is not a permissive licence")
    for p in sorted((root / "modo_sim").rglob("*")):
        if p.is_file() and LICENSE_FILE.match(p.name) and "__pycache__" not in p.parts:
            folder = p.parent.relative_to(root).as_posix()
            if folder not in BUNDLED:
                problems.append(f"{p.relative_to(root).as_posix()}: a licence file in a folder not listed in BUNDLED "
                                "(add the folder, its licence and its source to scripts/check_licences.py)")
    return problems


def report(rows: list[Row], extras: list[str], bundled_problems: list[str]) -> str:
    lines = ["# modo-sim licence report", "",
             f"Runtime dependencies installed here (core{', extras: ' + ', '.join(extras) if extras else ''}), "
             "from package metadata. Generated by `python scripts/check_licences.py`.", "",
             "| Distribution | Version | Licence | From | Status |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        status = ("ok" if r.ok else "**FLAGGED**") + (f" ({r.note})" if r.note else "")
        lines.append(f"| {r.name} | {r.version} | {r.licence or '-'} | {r.source} | {status} |")
    lines += ["", "Bundled third-party assets:", "", "| Folder | Licence | Source |", "| --- | --- | --- |"]
    lines += [f"| `{f}` | {lic} | {src} |" for f, (lic, _, src) in BUNDLED.items()]
    lines += ["", "Datasets used by the research code are not bundled: see DATA_PROVENANCE.md."]
    if bundled_problems:
        lines += ["", "Problems with bundled assets:", ""] + [f"- {p}" for p in bundled_problems]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="Also write the report to this Markdown file.")
    args = ap.parse_args(argv)
    dists, extras = runtime_distributions()
    rows = check_dependencies(dists)
    bundled = check_bundled()
    text = report(rows, extras, bundled)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    flagged = [r for r in rows if not r.ok]
    for r in flagged:
        print(f"FLAGGED: {r.name} {r.version}: {r.licence or 'no licence'} ({r.note})", file=sys.stderr)
    for p in bundled:
        print(f"FLAGGED: {p}", file=sys.stderr)
    print(f"{len(rows)} dependencies, {len(flagged)} flagged; {len(BUNDLED)} bundled asset folder(s), "
          f"{len(bundled)} problem(s)", file=sys.stderr)
    return 1 if flagged or bundled else 0


if __name__ == "__main__":
    sys.exit(main())
