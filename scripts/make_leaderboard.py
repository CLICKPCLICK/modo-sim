# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Write the tables of ``benchmarks/LEADERBOARD.md`` from the result files they summarise.

Each table is defined in ``benchmarks/leaderboard_tables.json``: its columns, and for every row the result
files behind it (one file per dynamics seed). Metrics are recomputed from the per-policy scores stored in the
files, at full precision, with the functions in ``modo_sim.bench.metrics``; numbers are rounded only when
printed. A row with several files shows mean ± sample standard deviation over them, or the values side by
side when the row says ``"join": " / "``.

The ``pee`` column is the physics-episode equivalent of each row's result file (how many physics episodes per
policy its ranking is worth, ``modo_sim.bench.metrics.physics_episode_equivalent``), read from
``research/results/analysis/physics_episode_equivalent.json`` or, for newer files, from the file's
``summary.core.physics_episode_equivalent``; it is not recomputed here. ``>N`` means the model beats every physics
subset up to N episodes; a dash means the file has no per-start-state scores. ``oracle_pee`` repeats the PEE of the
table's physics-oracle row (the first row whose label mentions the oracle, or the row ``oracle_row`` names) as
the reference on the same pool.

The ``real`` column is each row's real-data evidence, read only from committed real result files that the row
lists under ``"real"`` (issue #413): for a held-out real Push-T track file (``modo_sim.real.pusht_track``) the
1 s median T position error of the named entry (``world_model``, or a physics reference such as
``ref_default``) with its episode-bootstrap 95% interval; for a real-ground-truth ranking file
(``modo_sim.bench.real_results``) its Spearman with the number of real start poses. Rows without real evidence
show a dash. Nothing in this column is typed by hand.

In the markdown file a generated table sits between ``<!-- leaderboard:NAME -->`` and ``<!-- /leaderboard -->``.

    python scripts/make_leaderboard.py           # rewrite the tables in place
    python scripts/make_leaderboard.py --check   # exit 1 if a committed table differs from the result files
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import TRIVIAL_POLICIES, mmrv, spearman  # noqa: E402
from modo_sim.bench.verdicts import verdicts_from_rows  # noqa: E402

RESULTS = ROOT / "research" / "results"
CONFIG = ROOT / "benchmarks" / "leaderboard_tables.json"
PAGE = ROOT / "benchmarks" / "LEADERBOARD.md"
PEE_FILE = RESULTS / "analysis" / "physics_episode_equivalent.json"
DASH = "–"
BLOCK = re.compile(r"(<!-- leaderboard:(?P<name>[\w-]+) -->\n)(?P<body>.*?)(<!-- /leaderboard -->)", re.S)


def load_scores(spec: str | dict) -> list[dict]:
    """Per-policy rows ``{policy, gt, wm, replay}`` from one result file, whatever its layout.

    ``spec`` is a path under ``research/results`` or ``{"file": path, "key": "a.b"}``, where ``key`` picks
    one world model out of a file that holds several.
    """
    spec = {"file": spec} if isinstance(spec, str) else spec
    data = json.loads((RESULTS / spec["file"]).read_text(encoding="utf-8"))
    key = spec.get("key")
    if "runs" in data:  # one physics run, several world models (posts run 28)
        gt, wm = data["gt_final_coverage"], data["runs"][key]["wm_final_coverage"]
        return [{"policy": p, "gt": gt[p], "wm": wm[p], "replay": None} for p in gt]
    if "world_models" in data:  # GPU run 2: scores as lists aligned with data["policies"]
        w = data["world_models"][key]
        return [{"policy": p, "gt": g, "wm": m, "replay": r}
                for p, g, m, r in zip(data["policies"], data["gt_coverage"], w["wm_coverage"],
                                      w["replay_t_err_cm@10/50/100"])]
    rows = []
    for p in data["policies"]:
        for g, m in (("gt_final_coverage", "wm_final_coverage"), ("gt_coverage", "wm_coverage"),
                     ("gt_success", "wm_success")):
            if g in p:
                rows.append({"policy": p["policy"], "gt": p[g], "wm": p[m],
                             "replay": p.get("replay_t_err_cm@10/50/100"),
                             "gt_seeds": p.get(g + "_per_seed"), "wm_seeds": p.get(m + "_per_seed")})
                break
    return rows


def _replay(rows: list[dict], index: int) -> float:
    vals = [r["replay"][index] for r in rows if r["replay"] is not None and r["policy"].startswith("dp_")]
    return float(np.mean(vals)) if vals else math.nan


def file_metrics(rows: list[dict], cfg: dict) -> dict:
    gt = np.array([r["gt"] for r in rows], float)
    wm = np.array([r["wm"] for r in rows], float)
    clean = [r["wm"] for r in rows if r["policy"] == cfg.get("clean_policy", "expert_eps0")]
    core = [i for i, r in enumerate(rows) if r["policy"] not in set(TRIVIAL_POLICIES)]
    kappa = ffr = math.nan
    if rows and all(r.get("gt_seeds") is not None for r in rows):
        v = verdicts_from_rows([{"policy": r["policy"], "g": r["gt_seeds"], "w": r["wm_seeds"]} for r in rows],
                               "g", "w", cfg.get("pass_threshold", 0.95))
        if v:
            kappa, ffr = v["kappa"], v["false_fail_rate"]
    return {"spearman": spearman(gt, wm), "mmrv": mmrv(gt, wm), "gap": float(np.abs(gt - wm).mean()),
            "core": spearman(gt[core], wm[core]) if len(core) >= 3 else math.nan,
            "kappa": math.nan if kappa is None else kappa, "ffr": math.nan if ffr is None else ffr,
            "replay50": _replay(rows, 1), "replay100": _replay(rows, 2),
            "clean": float(clean[0]) if clean else math.nan}


@functools.lru_cache(maxsize=1)
def _pee_analysis() -> dict:
    if not PEE_FILE.exists():
        return {}
    return json.loads(PEE_FILE.read_text(encoding="utf-8")).get("files", {})


def file_pee(spec: str | dict) -> dict | None:
    """``{"pee", "pee_lower_bound"}`` of one result file, or None when it has no per-start-state PEE."""
    spec = {"file": spec} if isinstance(spec, str) else spec
    if spec.get("key") is not None:  # files holding several world models carry no per-start-state scores
        return None
    hit = _pee_analysis().get(spec["file"])
    if hit is None:
        data = json.loads((RESULTS / spec["file"]).read_text(encoding="utf-8"))
        core = (data.get("summary") or {}).get("core") or {} if isinstance(data, dict) else {}
        hit = core.get("physics_episode_equivalent")
    if not hit or "pee_lower_bound" not in hit:
        return None
    return {"pee": hit.get("pee"), "pee_lower_bound": hit["pee_lower_bound"], "pee_ci95": hit.get("pee_ci95")}


def _censored(x, bound) -> str:
    return f">{bound}" if x is None else str(x)


def fmt_one_pee(v: dict | None) -> str:
    """``PEE [low, high]``: a bound beyond half the start states (the curve does not cross there) shows as ``>N``."""
    if v is None:
        return DASH
    out = _censored(v["pee"], v["pee_lower_bound"])
    ci = v.get("pee_ci95")
    if ci:
        out += f" [{_censored(ci[0], v['pee_lower_bound'])}, {_censored(ci[1], v['pee_lower_bound'])}]"
    return out


def fmt_pee(values: list[dict | None]) -> str:
    """PEE cell: one value per file with its 95% interval, ``>N`` where censored, a dash without data."""
    if not values or all(v is None for v in values):
        return DASH
    return " / ".join(fmt_one_pee(v) for v in values)


def real_cell(specs: list) -> str:
    """The ``real`` column of one row, from its committed real result files (a dash when it has none)."""
    if not specs:
        return DASH
    from modo_sim.bench.real_results import is_real
    from modo_sim.real.pusht_track import validate as validate_track

    parts, kinds = [], set()
    for spec in specs:
        spec = {"file": spec} if isinstance(spec, str) else spec
        doc = json.loads((RESULTS / spec["file"]).read_text(encoding="utf-8"))
        if is_real(doc):
            s = doc["summary"]
            kinds.add("real ranking, Spearman")
            parts.append(f"{s['spearman']:.2f} ({s['seeds']} real start poses)")
            continue
        problems = validate_track(doc)
        if problems:
            raise ValueError(f"{spec['file']}: not a real result file: {problems[0]}")
        s = doc["summary"]
        h = s["horizons"][spec.get("horizon", "1s")]
        e = h[spec.get("entry", "world_model")]
        lo, hi = e["ci95"]["pos_cm_median"]
        kinds.add(f"held-out real Push-T ({s['heldout_episodes']} episodes), {spec.get('horizon', '1s')} median T "
                  "error, cm [95% CI]")
        parts.append(f"{e['pos_cm_median']:.2f} [{lo:.2f}, {hi:.2f}]")
    if len(kinds) != 1:
        raise ValueError(f"a row's real files must be of one kind, got {sorted(kinds)}")
    return f"{kinds.pop()}: " + " / ".join(parts)


def oracle_row(cfg: dict) -> dict | None:
    """The table's physics-oracle row: ``cfg["oracle_row"]`` (an index) or the first label naming the oracle."""
    if "oracle_row" in cfg:
        return cfg["rows"][cfg["oracle_row"]]
    return next((r for r in cfg["rows"] if "oracle" in r.get("label", "").lower()), None)


def fmt(values: list[float], digits: int, join: str | None) -> str:
    if any(math.isnan(v) for v in values):
        return "undefined" if all(math.isnan(v) for v in values) else "n/a"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    if join:
        return join.join(f"{v:.{digits}f}" for v in values)
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def render_table(cfg: dict) -> str:
    cols = cfg["columns"]
    lines = ["| " + " | ".join(c["title"] for c in cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    oracle = oracle_row(cfg)
    oracle_pee = fmt_pee([file_pee(f) for f in oracle["files"]]) if oracle else DASH
    for row in cfg["rows"]:
        per_file = [file_metrics(load_scores(f), cfg) for f in row["files"]]
        cells = []
        for c in cols:
            if "text" in c:  # a fixed cell taken from the row, e.g. its label
                cells.append(row.get(c["text"], ""))
            elif c["metric"] == "pee":
                cells.append(fmt_pee([file_pee(f) for f in row["files"]]))
            elif c["metric"] == "oracle_pee":
                cells.append(oracle_pee)
            elif c["metric"] == "real":
                cells.append(real_cell(row.get("real", [])))
            elif c["metric"] == "replay":
                cells.append(" / ".join(fmt([m[k] for m in per_file], 1, None) if len(per_file) == 1
                                        else f"{np.mean([m[k] for m in per_file]):.1f}"
                                        for k in ("replay50", "replay100")))
            else:
                cells.append(fmt([m[c["metric"]] for m in per_file], c.get("digits", 2),
                                 row.get("join")) if not (c["metric"] == "spearman" and row.get("undefined"))
                             else "undefined")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="Exit 1 if a committed table differs; write nothing.")
    args = ap.parse_args(argv)
    tables = json.loads(CONFIG.read_text(encoding="utf-8"))["tables"]
    page = PAGE.read_text(encoding="utf-8")
    found, stale = set(), []

    def repl(m: re.Match) -> str:
        name = m["name"]
        found.add(name)
        new = render_table(tables[name])
        if new != m["body"]:
            stale.append(name)
        return m.group(1) + new + m.group(4)

    out = BLOCK.sub(repl, page)
    missing = sorted(set(tables) - found)
    if missing:
        print("tables in the config without a block in LEADERBOARD.md:", ", ".join(missing))
        return 1
    if args.check:
        if stale:
            print("out of date:", ", ".join(stale), "- run python scripts/make_leaderboard.py")
            return 1
        print(f"{len(found)} tables match the result files")
        return 0
    PAGE.write_text(out, encoding="utf-8")
    print(f"wrote {len(found)} tables ({len(stale)} changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
