# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Build the Modo website sources from the README and the leaderboard.

The README stays the single source of truth: this script splits it into pages by its
``##`` sections, fixes links so they work on the site, and adds the hand-written pages
in ``website/pages``. Output goes to ``website/docs`` (generated, not committed).

    python website/build.py && mkdocs build -f website/mkdocs.yml
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "website" / "docs"
BLOB = "https://github.com/CLICKPCLICK/modo-sim/blob/main/"
TREE = "https://github.com/CLICKPCLICK/modo-sim/tree/main/"

# README "##" section title (prefix) -> site page.
PAGES = {
    "Status": "start.md",
    "Install": "start.md",
    "Use": "start.md",
    "Vectorized environments": "start.md",
    "Headless rendering": "start.md",
    "Task definition": "tasks.md",
    "Second task": "tasks.md",
    "Third task": "tasks.md",
    "Baselines": "baselines.md",
    "World Model v0": "world-model.md",
    "Fidelity Benchmark": "benchmark.md",
    "Datasets": "datasets.md",
    "Architecture": "architecture.md",
    "Roadmap": "architecture.md",
    "Changelog": "changelog.md",
    "Citation": "cite.md",
    "Contributing": "cite.md",
    "License and attribution": "cite.md",
}
TITLES = {
    "start.md": "Get started",
    "tasks.md": "Tasks",
    "baselines.md": "Baselines",
    "world-model.md": "World Model v0",
    "benchmark.md": "Fidelity Benchmark",
    "datasets.md": "Datasets",
    "architecture.md": "Architecture and roadmap",
    "changelog.md": "Changelog",
    "cite.md": "Cite, contribute, license",
}


def slug(text: str) -> str:
    """GitHub-style heading anchor."""
    text = re.sub(r"[`*_\[\]]|\(.*?\)\]", "", text.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def page_for(title: str) -> str | None:
    for prefix, page in PAGES.items():
        if title.startswith(prefix):
            return page
    return None


def fix_links(md: str, anchors: dict[str, str], here: str, rel: str = "") -> str:
    def repl(m: re.Match) -> str:
        text, target = m.group(1), m.group(2)
        if target.startswith(("http://", "https://", "mailto:")):
            return m.group(0)
        if target.startswith("#"):
            page = anchors.get(target[1:])
            if page and page != here:
                return f"[{text}]({page}{target})"
            return m.group(0)
        target = rel + target
        path = target.split("#")[0]
        if path.startswith("docs/assets/"):
            return f"[{text}]({target[len('docs/'):]})"
        base = TREE if (ROOT / path).is_dir() else BLOB
        return f"[{text}]({base}{target.lstrip('./')})"

    return re.sub(r"\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^)\s]+)\)", repl, md)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    shutil.copytree(ROOT / "docs" / "assets", OUT / "assets")

    readme = (ROOT / "README.md").read_text()
    parts = re.split(r"^## ", readme, flags=re.M)
    sections: dict[str, list[str]] = {}
    anchors: dict[str, str] = {}
    for part in parts[1:]:
        title = part.splitlines()[0].strip()
        page = page_for(title)
        if page is None:
            raise SystemExit(f"README section not mapped to a page: {title!r}")
        sections.setdefault(page, []).append("## " + part)
        for h in re.findall(r"^#{2,4} (.+)$", "## " + part, flags=re.M):
            anchors[slug(h)] = page

    for page, chunks in sections.items():
        body = fix_links("".join(chunks), anchors, page)
        (OUT / page).write_text(f"# {TITLES[page]}\n\n{body}")

    board = (ROOT / "benchmarks" / "LEADERBOARD.md").read_text()
    board = fix_links(board, anchors, "leaderboard.md", rel="benchmarks/")
    form = (ROOT / "website" / "pages" / "_submit_form.md").read_text()
    (OUT / "leaderboard.md").write_text(board + "\n\n" + form)

    shutil.copy(ROOT / "website" / "pages" / "_modo.css", OUT / "modo.css")
    for f in (ROOT / "website" / "pages").glob("*.md"):
        if not f.name.startswith("_"):
            shutil.copy(f, OUT / f.name)
    print("built", sorted(p.name for p in OUT.glob("*.md")))


if __name__ == "__main__":
    main()
