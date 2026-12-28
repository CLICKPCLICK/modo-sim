# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Keep the Hugging Face cards under cards/ consistent with the repository (issue #451).

    python scripts/check_cards.py            # exit 1 and list every problem
    python scripts/check_cards.py --write    # regenerate the result tables in the cards

Checks every card:

* **Result tables.** A table of benchmark numbers in a card sits between ``<!-- card-table:NAME -->`` and
  ``<!-- /card-table -->`` and is generated from committed result files, like the leaderboard tables
  (``scripts/make_leaderboard.py``, whose loaders and metrics this script reuses). ``CARD_TABLES`` names, for every
  row, its result files, or a row of ``benchmarks/leaderboard_tables.json`` so the card follows the leaderboard.
  The check fails when a committed table differs from what the files give, when a row's files do not have the
  number of start states the table states, or when a card has a table of Spearman or MMRV numbers outside the
  markers.
* **Licence.** The card's front matter has ``license:`` equal to the project licence in ``pyproject.toml``.
* **Version.** A pinned ``modo-sim==X.Y.Z`` in a card must be the current version.
* **Registry.** Every result file a card table uses is in the results registry (``research/results/registry.json``).

``tests/test_check_cards.py`` runs the check on the repository and on deliberately wrong cards; CI runs it in the
``citation`` job of ``.github/workflows/tests.yml``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "cards"
MARKER = re.compile(r"(<!-- card-table:(?P<name>[\w-]+) -->\n)(?P<body>.*?)(<!-- /card-table -->)", re.DOTALL)
RESULT_COLUMNS = re.compile(r"^\|.*\b(Spearman|MMRV)\b.*\|\s*$", re.MULTILINE)

# card table name -> definition. A row has "files" (as in leaderboard_tables.json) or "leaderboard": [table, row].
CARD_TABLES: dict[str, dict[str, Any]] = {
    "kit-reference": {
        "card": "modo-fidelity-kit.md",
        "seeds": 50,
        "columns": [("World model", "label", 0), ("Spearman", "spearman", 2), ("MMRV", "mmrv", 3),
                    ("Mean abs. coverage gap", "gap", 3)],
        "rows": [
            {"label": "Physics oracle (upper reference)",
             "files": [{"file": "push_t/kaggle_run2_gpu.json", "key": "oracle"}]},
            {"label": "`world_model/wm.pt` (training seed 0)",
             "files": [{"file": "push_t/kaggle_run2_gpu.json", "key": "wm_gpu"}]},
            {"label": "same recipe, mean ± std over 3 training seeds", "leaderboard": ["gpu", 1]},
            {"label": "Frozen world (lower reference)",
             "files": [{"file": "push_t/kaggle_run2_gpu.json", "key": "frozen"}]},
        ],
    },
}


def _leaderboard_module():
    spec = importlib.util.spec_from_file_location("make_leaderboard", ROOT / "scripts" / "make_leaderboard.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("make_leaderboard", mod)
    spec.loader.exec_module(mod)
    return mod


def _row_files(row: dict) -> list:
    if "files" in row:
        return row["files"]
    table, index = row["leaderboard"]
    tables = json.loads((ROOT / "benchmarks" / "leaderboard_tables.json").read_text(encoding="utf-8"))["tables"]
    return tables[table]["rows"][index]["files"]


def _file_seeds(spec: str | dict) -> int | None:
    """Start states of a result file: summary.seeds, or a top-level seeds field."""
    spec = {"file": spec} if isinstance(spec, str) else spec
    data = json.loads((ROOT / "research" / "results" / spec["file"]).read_text(encoding="utf-8"))
    seeds = data.get("summary", {}).get("seeds") if isinstance(data.get("summary"), dict) else None
    return seeds if seeds is not None else data.get("seeds")


def render(name: str) -> str:
    """The generated Markdown table of one card table."""
    ml = _leaderboard_module()
    cfg = CARD_TABLES[name]
    cols = cfg["columns"]
    lines = ["| " + " | ".join(c[0] for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in cfg["rows"]:
        metrics = [ml.file_metrics(ml.load_scores(f), {}) for f in _row_files(row)]
        cells = [row["label"] if key == "label" else ml.fmt([m[key] for m in metrics], digits, None)
                 for _, key, digits in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _registry_files() -> set[str]:
    reg = json.loads((ROOT / "research" / "results" / "registry.json").read_text(encoding="utf-8"))
    files = reg.get("files", [])
    names = {f.get("path") or f.get("file") for f in files} if isinstance(files, list) else set(files)
    return {n.removeprefix("research/results/") for n in names if n}


def _version_and_licence() -> tuple[str, str]:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    licence = re.search(r'^license\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return (version.group(1) if version else ""), (licence.group(1) if licence else "")


def check(cards_dir: Path = CARDS) -> list[str]:
    problems: list[str] = []
    version, licence = _version_and_licence()
    registry = _registry_files()
    by_card: dict[str, list[str]] = {}
    for name, cfg in CARD_TABLES.items():
        by_card.setdefault(cfg["card"], []).append(name)
        for row in cfg["rows"]:
            for f in _row_files(row):
                path = f if isinstance(f, str) else f["file"]
                if path not in registry:
                    problems.append(f"card table {name}: {path} is not in research/results/registry.json")
                seeds = _file_seeds(f)
                if cfg.get("seeds") is not None and seeds is not None and seeds != cfg["seeds"]:
                    problems.append(f"card table {name}: {path} has {seeds} start states, the table states "
                                    f"{cfg['seeds']}")
    for card in sorted(cards_dir.glob("*.md")):
        text = card.read_text(encoding="utf-8")
        where = f"cards/{card.name}"
        lic = re.search(r"\A---\n.*?^license:\s*(\S+).*?^---$", text, re.DOTALL | re.MULTILINE)
        if not lic:
            problems.append(f"{where}: no license in the front matter")
        elif lic.group(1).lower() != licence.lower():
            problems.append(f"{where}: license {lic.group(1)} differs from the project licence {licence}")
        for pinned in re.findall(r"modo-sim==(\d+\.\d+\.\d+)", text):
            if pinned != version:
                problems.append(f"{where}: pins modo-sim=={pinned}, the current version is {version}")
        found = {m.group("name"): m for m in MARKER.finditer(text)}
        for name in by_card.get(card.name, []):
            if name not in found:
                problems.append(f"{where}: the generated table {name} is missing (<!-- card-table:{name} -->)")
            elif found[name].group("body") != render(name):
                problems.append(f"{where}: table {name} differs from the result files; run "
                                "python scripts/check_cards.py --write")
        for name in found:
            if name not in CARD_TABLES:
                problems.append(f"{where}: card-table:{name} is not defined in scripts/check_cards.py")
        outside = MARKER.sub("", text)
        for m in RESULT_COLUMNS.finditer(outside):
            problems.append(f"{where}: a table of benchmark numbers outside card-table markers: "
                            f"{m.group(0).strip()[:80]}")
    return problems


def write(cards_dir: Path = CARDS) -> list[str]:
    changed = []
    for card in sorted(cards_dir.glob("*.md")):
        text = card.read_text(encoding="utf-8")
        new = MARKER.sub(lambda m: m.group(1) + render(m.group("name")) + m.group(4)
                         if m.group("name") in CARD_TABLES else m.group(0), text)
        if new != text:
            card.write_text(new, encoding="utf-8")
            changed.append(card.name)
    return changed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--write", action="store_true", help="Regenerate the card tables from the result files.")
    args = p.parse_args(argv)
    if args.write:
        changed = write()
        print("rewrote " + (", ".join(changed) if changed else "nothing"))
    problems = check()
    for line in problems:
        print(line)
    print(f"{len(problems)} card problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
