# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Leave-one-family-out for every stored mixed-family result file (issue #368).

``benchmarks/family_holdout.py`` analyses one file. This script finds every committed result file that keeps
per-start-state scores and runs the same ``analyse`` on it, in two groups that are reported separately:

* **(a)** files with at least three policy families apart from ``random`` and ``hold``, analysed as
  ``family_holdout.py`` does by default;
* **(b)** files with exactly two such families plus ``random`` and ``hold`` (the mixed tracks on Push-T, Push-L and
  posts: Diffusion Policy and the scripted planner), analysed with ``random`` and ``hold`` kept as a third family
  ("reference"), as ``family_holdout.py --keep-references`` does. Leaving the reference family out then shows
  how much of the pool's Spearman the two anchors carry.

It writes one analysis JSON and the summary table in ``docs/benchmark/results.md``; ``--check`` fails when either
is out of date. No new rollouts.

    python benchmarks/family_holdout_all.py            # rewrite the JSON and the table
    python benchmarks/family_holdout_all.py --check    # what CI runs
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "benchmarks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from family_holdout import analyse, family  # noqa: E402

RESULTS = ROOT / "research" / "results"
OUT = RESULTS / "analysis" / "family_holdout_all.json"
DOC = ROOT / "docs" / "benchmark" / "results.md"
BLOCK = re.compile(r"(<!-- family-holdout-all -->\n)(.*?)(<!-- /family-holdout-all -->)", re.S)
RESAMPLES, SEED = 2000, 0


def candidates() -> list[tuple[str, str, dict]]:
    """``(path relative to research/results, group, file)`` for every committed result file that qualifies."""
    status = {e["path"]: e.get("status") for e in json.loads((RESULTS / "registry.json").read_text())["files"]}
    out = []
    for path in sorted(RESULTS.rglob("*.json")):
        rel = path.relative_to(RESULTS).as_posix()
        if rel.startswith("analysis/") or rel == "registry.json":
            continue
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        pol = d.get("policies") if isinstance(d, dict) else None
        if not pol or not isinstance(pol, list) or not isinstance(pol[0], dict) \
                or any("gt_final_coverage_per_seed" not in r for r in pol):
            continue
        fams = Counter(family(r["policy"]) for r in pol)
        refs = fams.pop("reference", 0)
        if len(fams) >= 3:
            group = "a"
        elif len(fams) == 2 and refs >= 2:
            group = "b"
        else:
            continue
        out.append((rel, group, {"doc": d, "status": status.get(rel)}))
    return out


def run(resamples: int | None = None, seed: int = SEED) -> dict:
    resamples = RESAMPLES if resamples is None else resamples
    files = {}
    for rel, group, info in candidates():
        rows = info["doc"]["policies"]
        names = [r["policy"] for r in rows]
        G = np.array([r["gt_final_coverage_per_seed"] for r in rows], float)
        W = np.array([r["wm_final_coverage_per_seed"] for r in rows], float)
        s = info["doc"].get("summary") or {}
        files[rel] = {"group": group, "keep_references": group == "b", "registry_status": info["status"],
                      "env_id": s.get("env_id", "ModoPushT-v0"), "world_model": s.get("world_model"),
                      "n_start_states": int(G.shape[1]),
                      **analyse(names, G, W, resamples, seed, keep_references=group == "b")}
    return {"description": "family_holdout.analyse on every committed result file with per-start-state scores: "
                           "group a = at least three policy families besides random and hold (default analysis); "
                           "group b = two families plus random and hold, analysed with random and hold kept as a "
                           "third family ('reference').",
            "resamples": resamples, "seed": seed, "files": files}


def _ci(d: dict | None) -> str:
    if not d:
        return "–"
    if d["lo"] is None:
        return f"{d['value']:.2f}"
    return f"{d['value']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]"


def table(res: dict) -> str:
    """Markdown summary: pool Spearman and Spearman without each family, with 95% start-state intervals."""
    lines = []
    for group, title in (("a", "Files with at least three policy families (random and hold left out)"),
                         ("b", "Two-family mixed files, random and hold kept as a third family (\"reference\")")):
        rows = [(k, v) for k, v in res["files"].items() if v["group"] == group and v["registry_status"] == "current"]
        lines += [f"**{title}** ({len(rows)} files, registry status current)", "",
                  "| Result file | Task | Start states | Spearman, pool | Spearman without each family |",
                  "| --- | --- | --- | --- | --- |"]
        for k, v in rows:
            loo = "; ".join(f"{f}: {_ci(d)}" for f, d in v["leave_one_out"].items()) or "–"
            lines.append(f"| `{k}` | {v['env_id']} | {v['n_start_states']} | {_ci(v['pool'])} | {loo} |")
        lines.append("")
    return "\n".join(lines)


def _rel(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _dump(res: dict) -> str:
    """JSON with one line per result file, so the file stays small as results are added."""
    head = {k: v for k, v in res.items() if k != "files"}
    lines = ["{"] + [f" {json.dumps(k)}: {json.dumps(v)}," for k, v in head.items()] + [' "files": {']
    items = list(res["files"].items())
    lines += [f"  {json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}" + ("," if i < len(items) - 1 else "")
              for i, (k, v) in enumerate(items)]
    return "\n".join(lines + [" }", "}"]) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="exit 1 if the JSON or the table is out of date")
    a = p.parse_args(argv)
    res = run()
    text = _dump(res)
    doc = DOC.read_text(encoding="utf-8")
    m = BLOCK.search(doc)
    if m is None:
        print(f"{DOC} has no <!-- family-holdout-all --> block")
        return 1
    new_doc = doc[:m.start(2)] + table(res) + doc[m.end(2):]
    if a.check:
        stale = [_rel(x) for x, new in ((OUT, text), (DOC, new_doc))
                 if not x.exists() or x.read_text(encoding="utf-8") != new]
        if stale:
            new = sorted(set(res["files"]) - set(json.loads(OUT.read_text())["files"])) if OUT.exists() else []
            print("out of date:", ", ".join(stale), "- run python benchmarks/family_holdout_all.py"
                  + (f" (not analysed yet: {', '.join(new)})" if new else ""))
            return 1
        print(f"{len(res['files'])} files, up to date")
        return 0
    OUT.write_text(text, encoding="utf-8")
    DOC.write_text(new_doc, encoding="utf-8")
    print(f"{len(res['files'])} files -> {_rel(OUT)} and the table in {_rel(DOC)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
