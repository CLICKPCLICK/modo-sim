# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Per-level results with 95% intervals for docs/benchmark/difficulty.md, generated from the committed result files.

Each level holds only about 27 start states, so a single number per level says little on its own. Every table on
the difficulty page is drawn from the stored result files by this script, with the start-state bootstrap interval
that each file already carries (``summary.ci95.spearman`` and ``summary.verdicts.ci95``), so the noise shows in the
table itself.

    python benchmarks/difficulty_results.py          # rewrite the tables
    python benchmarks/difficulty_results.py --check  # fail if a table differs from the result files
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results" / "push_t"
DOC = ROOT / "docs" / "benchmark" / "difficulty.md"
LEVELS = ("easy", "medium", "hard")

MODELS = {  # block name -> result file of each level
    "kit": {"easy": "fidelity_wm_kit_mixed_difficulty_easy_kaggle_run108b.json",
            "medium": "fidelity_wm_kit_mixed_difficulty_medium_kaggle_run108c.json",
            "hard": "fidelity_wm_kit_mixed_difficulty_hard_kaggle_run108d.json"},
    "big-mix20-s0": {"easy": "fidelity_wm_big_mix20_s0_mixed_difficulty_easy_kaggle_run110a.json",
                     "medium": "fidelity_wm_big_mix20_s0_mixed_difficulty_medium_kaggle_run110b.json",
                     "hard": "fidelity_wm_big_mix20_s0_mixed_difficulty_hard_kaggle_run110c.json"},
    "big-mix20-s1": {"easy": "fidelity_wm_big_mix20_s1_mixed_difficulty_easy_kaggle_run111a.json",
                     "medium": "fidelity_wm_big_mix20_s1_mixed_difficulty_medium_kaggle_run113a.json",
                     "hard": "fidelity_wm_big_mix20_s1_mixed_difficulty_hard_kaggle_run111b.json"},
    "big-mix20-s2": {"easy": "fidelity_wm_big_mix20_s2_mixed_difficulty_easy_kaggle_run112a.json",
                     "medium": "fidelity_wm_big_mix20_s2_mixed_difficulty_medium_kaggle_run113b.json",
                     "hard": "fidelity_wm_big_mix20_s2_mixed_difficulty_hard_kaggle_run112b.json"},
}


def _num(x: float, nd: int) -> str:
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")                      # no "-0.00"
    return s.replace("-", "\u2212") if s.startswith("-") else s


def table(files: dict[str, str]) -> str:
    """Markdown table of one model's three levels, with 95% intervals from the result files."""
    lines = ["| Level | Start states | Spearman [95% CI] | Mean abs. gap | Kappa [95% CI] | False fail rate |",
             "| --- | --- | --- | --- | --- | --- |"]
    for lvl in LEVELS:
        s = json.loads((RESULTS / files[lvl]).read_text(encoding="utf-8"))["summary"]
        if s.get("difficulty") != lvl:
            raise ValueError(f"{files[lvl]} is not a {lvl} result (difficulty={s.get('difficulty')!r})")
        v, ci, kci = s["verdicts"], s["ci95"]["spearman"], s["verdicts"]["ci95"]["kappa"]
        lines.append(f"| {lvl} | {s['seeds']} | {_num(s['spearman'], 3)} [{_num(ci[0], 2)}, {_num(ci[1], 2)}] | "
                     f"{_num(s['mean_abs_gap'], 3)} | {_num(v['kappa'], 2)} [{_num(kci[0], 2)}, {_num(kci[1], 2)}] | "
                     f"{_num(v['false_fail_rate'], 3)} |")
    return "\n".join(lines) + "\n"


def render(doc: str) -> str:
    for name, files in MODELS.items():
        pat = re.compile(rf"(<!-- difficulty-results:{re.escape(name)} -->\n)(.*?)(<!-- /difficulty-results -->)", re.S)
        if not pat.search(doc):
            raise ValueError(f"{DOC.name} has no block for {name}")
        doc = pat.sub(lambda m, f=files: m.group(1) + table(f) + m.group(3), doc, count=1)
    return doc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    old = DOC.read_text(encoding="utf-8")
    new = render(old)
    if a.check:
        if new != old:
            print(f"{DOC.relative_to(ROOT)} is out of date: run python benchmarks/difficulty_results.py")
            return 1
        print("difficulty tables match the result files")
        return 0
    DOC.write_text(new, encoding="utf-8")
    print(f"wrote {DOC.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
