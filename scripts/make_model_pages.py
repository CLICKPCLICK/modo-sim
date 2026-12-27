# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Write one docs page per leaderboard row, generated from the result files behind it.

    python scripts/make_model_pages.py                       # writes docs/benchmark/models/
    python scripts/make_model_pages.py --out some/folder     # elsewhere

The rows are the ones in ``benchmarks/leaderboard_tables.json`` (the same rows as ``benchmarks/LEADERBOARD.md``).
Each page shows the row's metrics recomputed from its result files with the leaderboard's own code
(``scripts/make_leaderboard.py``): Spearman over all policies and over the core pool, MMRV, the mean gap and,
where the files hold per-start-state values, the episode-verdict kappa and false-fail rate. Where a result file
recorded them it also shows the 95% intervals, the physics-episode equivalent, the verdict counts, the per-policy
scores, the exact command, the versions and a link to the file. ``index.md`` lists every page.

The pages are build output, like ``docs/benchmark/leaderboard.md``: the website build runs this script, and the
folder is not committed (it is in ``.gitignore``). Every number on a page comes from a committed result file. The
output is deterministic: the same result files give byte-identical pages.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOB = "https://github.com/CLICKPCLICK/modo-sim/blob/main/"
_spec = importlib.util.spec_from_file_location("make_leaderboard", ROOT / "scripts" / "make_leaderboard.py")
lb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lb)

TABLE_TITLES = {
    "mixed-v1": "Mixed-family track, Protocol 1.0 rollouts",
    "gpu": "Push-T GPU track (Protocol v0.1)",
    "cpu": "Push-T CPU track (Protocol v0.1)",
    "push-l": "Push-L track (Protocol v0.1)",
    "mixed-family": "Push-T mixed-family track (Protocol v0.1)",
    "push-l-mixed": "Push-L mixed-family track (Protocol v0.1)",
    "posts": "Push-T with posts (Protocol v0.1)",
}
METRICS = (("spearman", "Spearman, all policies", 2), ("core", "Spearman, core (without random and hold)", 2),
           ("mmrv", "MMRV", 3), ("gap", "Mean absolute coverage gap", 3), ("kappa", "Episode-verdict kappa", 2),
           ("ffr", "False-fail rate", 2), ("clean", "Clean planner, imagined coverage", 3))


def slug(text: str) -> str:
    s = re.sub(r"`[^`]*`", "", text)
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:60].strip("-") or "model"


def _num(x, digits: int) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def _file_of(spec) -> tuple[str, str | None]:
    return (spec, None) if isinstance(spec, str) else (spec["file"], spec.get("key"))


def _summary(spec) -> dict:
    """The summary of a result file (or of one world model inside a multi-model file), {} if it has none."""
    name, key = _file_of(spec)
    data = json.loads((lb.RESULTS / name).read_text(encoding="utf-8"))
    if key and isinstance(data.get("world_models"), dict) and isinstance(data["world_models"].get(key), dict):
        return data["world_models"][key].get("summary", {}) or {}
    return data.get("summary", {}) if isinstance(data.get("summary"), dict) else {}


def page(table: str, cfg: dict, row: dict) -> str:
    """The Markdown page of one leaderboard row."""
    files = row["files"]
    per_file = [lb.file_metrics(lb.load_scores(f), cfg) for f in files]
    shown = {c["metric"] for c in cfg["columns"] if "metric" in c} | {"spearman", "core", "mmrv", "gap"}
    title = re.sub(r"\s+", " ", row["label"]).strip()
    out = [f"# {title}", "", f"Leaderboard table: **{TABLE_TITLES.get(table, table)}** "
           f"([leaderboard](../leaderboard.md)). " + (f"Submitted by {row['submitted']}. " if row.get("submitted")
                                                       else "") + f"{len(files)} result file(s).", ""]
    # metrics, recomputed like the leaderboard
    out += ["## Metrics", "", "Recomputed from the per-policy scores in the result files, with the leaderboard's code.",
            ""]
    head = ["Metric"] + ([_file_of(f)[0].split("/")[-1] for f in files] if len(files) > 1 else ["Value"])
    if len(files) > 1:
        head.append("Mean ± std" if not row.get("join") else "Together")
    out += ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    for key, label, digits in METRICS:
        if key not in shown and key not in ("kappa", "ffr"):
            continue
        vals = [m[key] for m in per_file]
        if all(isinstance(v, float) and math.isnan(v) for v in vals) and key in ("kappa", "ffr", "clean"):
            continue
        if key == "spearman" and row.get("undefined"):
            cells = ["undefined"] * len(files)
        else:
            cells = [_num(v, digits) for v in vals]
        if len(files) > 1:
            cells.append("undefined" if key == "spearman" and row.get("undefined")
                         else lb.fmt(vals, digits, row.get("join")))
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("")
    # what the files recorded themselves
    for spec in files:
        name, key = _file_of(spec)
        s = _summary(spec)
        out += [f"## Result file `{name}`" + (f" (`{key}`)" if key else ""), "",
                f"[Open the file on GitHub]({BLOB}research/results/{name})", ""]
        facts = []
        for k, label in (("world_model", "World model"), ("env_id", "Task"), ("protocol", "Protocol"),
                         ("n_policies", "Policies"), ("seeds", "Start states"), ("first_seed", "First start state"),
                         ("horizon", "Horizon"), ("modo_version", "modo-sim"), ("mujoco_version", "MuJoCo"),
                         ("git_commit", "Commit")):
            if s.get(k) is not None:
                facts.append(f"| {label} | {s[k]} |")
        if facts:
            out += ["| | |", "| --- | --- |"] + facts + [""]
        ci = (s.get("ci95") or {}).get("spearman")
        cci = ((s.get("core") or {}).get("ci95") or {}).get("spearman")
        if ci or cci:
            out += ["95% bootstrap intervals over start states, as recorded in the file:", ""]
            if ci:
                out.append(f"- Spearman, all policies: [{_num(ci[0], 2)}, {_num(ci[1], 2)}]")
            if cci:
                out.append(f"- Spearman, core: [{_num(cci[0], 2)}, {_num(cci[1], 2)}]")
            out.append("")
        pee = (s.get("core") or {}).get("physics_episode_equivalent")
        if pee:
            worth = (f"about {pee['pee']}" if pee.get("pee") is not None
                     else f"more than {pee.get('pee_lower_bound')}")
            out += [f"Physics-episode equivalent: the core ranking is worth {worth} physics episodes per policy.", ""]
        v = s.get("verdicts")
        if isinstance(v, dict) and v.get("n_episodes"):
            out += ["Episode verdicts (pass = final coverage at or above "
                    f"{v.get('threshold', 0.95)}), as recorded in the file:", "",
                    "| Both pass | Both fail | False pass | False fail | Agreement | Kappa |",
                    "| --- | --- | --- | --- | --- | --- |",
                    f"| {v.get('both_pass')} | {v.get('both_fail')} | {v.get('false_pass')} | {v.get('false_fail')} | "
                    f"{_num(v.get('agreement'), 2)} | {_num(v.get('kappa'), 2)} |", ""]
        rows = lb.load_scores(spec)
        out += ["| Policy | Physics coverage | Imagined coverage | Difference |", "| --- | --- | --- | --- |"]
        out += [f"| `{r['policy']}` | {_num(r['gt'], 3)} | {_num(r['wm'], 3)} | {_num(r['wm'] - r['gt'], 3)} |"
                for r in rows]
        out.append("")
        if s.get("command"):
            out += ["Command that wrote the file:", "", "```", str(s["command"]), "```", "",
                    "Rerun it and compare with `modo-eval reproduce` (see the reproduction page).", ""]
    return "\n".join(out).rstrip() + "\n"


def build() -> dict[str, str]:
    """All pages as ``{file name: text}`` (index included); nothing is written."""
    tables = json.loads(lb.CONFIG.read_text(encoding="utf-8"))["tables"]
    pages: dict[str, str] = {}
    index = ["# Model pages", "", "One page per leaderboard row, generated from the result files behind it.", ""]
    for table in sorted(tables, key=lambda t: (t != "mixed-v1", t)):
        cfg = tables[table]
        index += [f"## {TABLE_TITLES.get(table, table)}", ""]
        for row in cfg["rows"]:
            name = f"{table}-{slug(row['label'])}.md"
            n = 2
            while name in pages:
                name = f"{table}-{slug(row['label'])}-{n}.md"
                n += 1
            pages[name] = page(table, cfg, row)
            label = re.sub(r"\s+", " ", row["label"]).replace("`", "")
            index.append(f"- [{label}]({name})")
        index.append("")
    pages["index.md"] = "\n".join(index).rstrip() + "\n"
    return pages


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "benchmark" / "models")
    a = p.parse_args(argv)
    pages = build()
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("*.md"):   # a removed leaderboard row leaves no stale page
        if old.name not in pages:
            old.unlink()
    for name, text in pages.items():
        (a.out / name).write_text(text, encoding="utf-8")
    print(f"wrote {len(pages)} pages to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
