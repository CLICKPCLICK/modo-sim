# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Baselines table (issue #429): does a world model rank policies better than signals that need no rollouts?

One table, built from committed result files only (no rollouts, no training), that puts the headline world model
next to cheap rollout-free ranking signals on the same policy pool and the same physics truth:

* **physics truth**: per-start-state final coverage of the mixed Push-T pool (five Diffusion Policy checkpoints,
  the scripted planner at noise 0, 0.25 and 0.5, ``random`` and ``hold``) on the 80 locked test start states,
  Protocol 1.0, as stored in the three headline result files (runs 88b to 88d). The three files hold the same
  physics values (checked);
* **world model**: the imagined per-start-state coverage of the same three files (three training seeds);
* **fitted Q evaluation** (``benchmarks/fqe_baseline.py``, run 89a) at gamma 0.95 and 0.98, five FQE seeds each;
* **world-model replay error** (issue #430): the block error 10 steps after the hand-over when the model replays
  each policy's executed physics actions open-loop, stored in the same three files (lower is better). The model
  predicts, but no policy acts inside it;
* **policy action error** (``benchmarks/offline_mixed_ranking.py``): distance of each policy's first action from
  the expert's recorded action on held-out expert windows (lower is better);
* any committed file whose top level has ``"kind": "baseline_scores"`` (see ``BASELINE_SCHEMA`` below). This is
  how later baselines (world-model action error on training seeds from ``benchmarks/wm_action_error.py``,
  linear and k-NN dynamics, a direct success predictor, importance sampling) add a row: they commit one such file and this script picks it up.

Episode verdicts (issue #493): rows that predict single episodes (the world model's imagined coverage, or a
``baseline_scores`` file with ``per_start_state``) are also scored on pass/fail verdicts over every (policy, start
state) episode: Cohen's kappa, agreement, false-pass and false-fail rates, in a second table.

Each row is scored against physics with Spearman, Kendall tau-b and MMRV on all policies and on the core pool
(without ``random`` and ``hold``). A row's point value is the mean over its replicates (world-model seeds, FQE
seeds, or one replicate). The 95% interval is a two-level bootstrap as in ``modo_sim.bench.seeds``: draw the
replicates with replacement, then draw start states with replacement (the same draw for every policy and every
replicate), and take the mean score over the drawn replicates. For a rollout-free signal the start-state level
moves only the physics side; for the world model both sides move together.

Validation loss: the only committed validation-loss scores are the Diffusion Policy denoising losses of the GPU
checkpoint pool (``offline_checkpoint_ranking_gpu_pool_heldout700000.json``). The scripted planner and the
references have no such loss, so there is no mixed-pool validation-loss row; the table lists it under
``not_in_table`` with the reason. A world model's validation loss on each policy's own data needs new model
evaluations and is added through a ``baseline_scores`` file.

It writes ``research/results/analysis/baselines_table.json`` and the table in ``docs/benchmark/baselines.md``;
``--check`` fails when either is out of date.

    python benchmarks/baselines_table.py            # rewrite the JSON and the table
    python benchmarks/baselines_table.py --check    # exit 1 if either is stale
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import TRIVIAL_POLICIES, kendall_tau_b, mmrv, spearman, success_coverage  # noqa: E402
from modo_sim.bench.verdicts import verdict_agreement  # noqa: E402

RESULTS = ROOT / "research" / "results"
OUT = RESULTS / "analysis" / "baselines_table.json"
DOC = ROOT / "docs" / "benchmark" / "baselines.md"
BLOCK = re.compile(r"(<!-- baselines-table -->\n)(.*?)(<!-- /baselines-table -->)", re.S)
RESAMPLES, SEED, LEVEL = 2000, 0, 0.95
METRICS = ("spearman", "kendall_tau_b", "mmrv")

HEADLINE = [f"push_t/fidelity_wm_big_mix20_s{i}_mixed_80seeds_p10_test_kaggle_run88{r}.json"
            for i, r in zip(range(3), "bcd")]
FQE = {0.95: "push_t/fqe_baseline_mixed_g095_5seeds_kaggle_run89a.json",
       0.98: "push_t/fqe_baseline_mixed_g098_5seeds_kaggle_run89a.json"}
ACTION_ERROR = "push_t/offline_mixed_ranking_heldout700000.json"
VAL_LOSS = "push_t/offline_checkpoint_ranking_gpu_pool_heldout700000.json"
REPLAY_KEY = "replay_t_err_cm@10/50/100"
SUCCESS = success_coverage("ModoPushT-v0")   # an episode passes in physics at this final coverage

BASELINE_SCHEMA = """A ``baseline_scores`` result file:
    {"kind": "baseline_scores",
     "signal": "short name of the signal",
     "description": "one line: what the score is and how it was computed",
     "higher_is_better": true,
     "replicates": [{"<policy>": score, ...}, ...],   # one dict per training seed or repeat; >= 1
     ...any provenance fields (command, git_commit, data, seeds)}
Every replicate must score every policy of the headline pool with a finite number."""


# ----------------------------------------------------------------------------- loading


def _load(rel: str, results: Path | None = None) -> dict:
    return json.loads(((results or RESULTS) / rel).read_text(encoding="utf-8"))


def physics_and_model(results: Path | None = None) -> tuple[list[str], np.ndarray, list[np.ndarray], dict]:
    """Policy names, physics matrix (policies x start states) and the world model's matrix for each seed file."""
    names: list[str] | None = None
    G: np.ndarray | None = None
    W: list[np.ndarray] = []
    info: dict[str, Any] = {"files": HEADLINE}
    for rel in HEADLINE:
        d = _load(rel, results)
        rows = d["policies"]
        n = [r["policy"] for r in rows]
        g = np.array([r["gt_final_coverage_per_seed"] for r in rows], dtype=float)
        if names is None:
            names, G = n, g
            s = d["summary"]
            info |= {"env_id": s.get("env_id"), "protocol": s.get("protocol"), "split": s.get("split"),
                     "first_seed": s.get("first_seed"), "n_start_states": int(g.shape[1]),
                     "horizon": s.get("horizon")}
        elif G is None or n != names or g.shape != G.shape or not np.array_equal(g, G):
            raise ValueError(f"{rel}: physics differs from {HEADLINE[0]}; the table needs one shared truth")
        W.append(np.array([r["wm_final_coverage_per_seed"] for r in rows], dtype=float))
    assert names is not None and G is not None
    return names, G, W, info


def builtin_baselines(results: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Rows from the committed rollout-free result files, and the signals that cannot be a row (with reasons)."""
    rows: list[dict[str, Any]] = []
    for gamma, rel in FQE.items():
        d = _load(rel, results)
        reps = len(d["policies"][0]["fqe_discounted_coverage"])
        rows.append({"signal": f"FQE, gamma {gamma:g}", "source": rel, "higher_is_better": True,
                     "description": "fitted Q evaluation on logged random and expert episodes (training seeds); "
                                    f"Q at {d['setting']['seeds']} start states from seed {d['setting']['first_seed']}",
                     "replicates": [{p["policy"]: float(p["fqe_discounted_coverage"][k]) for p in d["policies"]}
                                    for k in range(reps)]})
    # issue #430: the world model's open-loop error when it replays each policy's own physics actions, stored in
    # every headline file (10 steps after the hand-over; the shortest stored horizon); lower is better
    rows.append({"signal": "world-model replay error, 10 steps", "source": ", ".join(HEADLINE),
                 "higher_is_better": False,
                 "description": "block error (cm) 10 steps after the hand-over when the model replays the "
                                "policy's executed physics actions open-loop, on the same start states as physics",
                 "replicates": [{r["policy"]: float(r[REPLAY_KEY][0]) for r in _load(rel, results)["policies"]}
                                for rel in HEADLINE]})
    d = _load(ACTION_ERROR, results)
    rows.append({"signal": "policy action error", "source": ACTION_ERROR, "higher_is_better": False,
                 "description": f"first-action error (cm) against the expert on {d['held_out_windows']} held-out "
                                "expert windows",
                 "replicates": [{k: float(v) for k, v in d["action_error_cm"].items()}]})
    v = _load(VAL_LOSS, results)
    missing: list[dict[str, Any]] = [{"signal": "policy validation loss", "source": VAL_LOSS,
                "reason": "denoising loss exists only for Diffusion Policy checkpoints "
                          f"({len(v['scores'])} GPU-pool checkpoints); the scripted planner, random and hold "
                          "have no such loss, so it cannot rank the mixed pool"},
               {"signal": "world-model validation loss on each policy's data", "source": None,
                "reason": "needs new world-model evaluations on each policy's transitions; it can be added "
                          "as a baseline_scores file"}]
    return rows, missing


def discovered_baselines(results: Path | None = None) -> list[dict]:
    """Committed ``baseline_scores`` files (outside ``analysis/``)."""
    base = results or RESULTS
    out = []
    for path in sorted(base.rglob("*.json")):
        rel = path.relative_to(base).as_posix()
        if rel.startswith("analysis/") or rel == "registry.json":
            continue
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(d, dict) and d.get("kind") == "baseline_scores":
            b = {"signal": d["signal"], "source": rel, "higher_is_better": bool(d["higher_is_better"]),
                 "description": d.get("description", ""), "replicates": d["replicates"],
                 "budget": (d.get("training") or {}).get("episodes_per_policy")}
            if "per_start_state" in d:   # optional (issue #493): episode-level predictions, scored as verdicts
                b |= {k: d[k] for k in ("per_start_state", "pass_threshold", "start_states")}
            out.append(b)
    return out


def split_budget_variants(found: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep one file per signal: the one fitted on the most physics episodes per policy.

    Smaller-budget files of the same signal (for example run 102e's 10 and 30 start states per policy for the
    direct success predictor) are budget ablations, not extra table rows; they are listed under ``not_in_table``.
    Two files of one signal with the same (or no) budget are still an error.
    """
    by_signal: dict[str, list[dict]] = {}
    for b in found:
        by_signal.setdefault(b["signal"], []).append(b)
    keep, skipped = [], []
    for signal, group in by_signal.items():
        budgets = [b.get("budget") for b in group]
        if len(group) > 1 and (None in budgets or len(set(budgets)) != len(budgets)):
            raise ValueError(f"two rows share a signal name: {[signal] * len(group)}")
        group = sorted(group, key=lambda b: b.get("budget") or 0, reverse=True)
        keep.append(group[0])
        skipped += [{"signal": f"{signal} ({b['budget']} episodes per policy)", "source": b["source"],
                     "reason": f"budget ablation: the table uses the {group[0]['budget']}-episode fit "
                               f"({group[0]['source']})"} for b in group[1:]]
    return keep, skipped


# ----------------------------------------------------------------------------- scoring


def _metrics(g: np.ndarray, p: np.ndarray) -> dict:
    if np.std(g) == 0 or np.std(p) == 0:
        return {k: float("nan") for k in METRICS}
    return {"spearman": spearman(g, p), "kendall_tau_b": kendall_tau_b(g, p), "mmrv": mmrv(g, p)}


def score_row(G: np.ndarray, preds: list[np.ndarray], keep: np.ndarray, n_boot: int, seed: int,
              level: float = LEVEL) -> dict:
    """Point value and two-level bootstrap interval of each metric for one row.

    ``G`` is physics (policies x start states); each element of ``preds`` is one replicate, either a matrix of
    the same shape (the world model, resampled with the start states) or a vector (a rollout-free score)."""
    G = G[keep]
    P = [p[keep] for p in preds]
    n_rep, n_start = len(P), G.shape[1]

    def mean_of(idx: np.ndarray | None, reps) -> dict:
        g = G.mean(1) if idx is None else G[:, idx].mean(1)
        each = []
        for r in reps:
            p = P[r]
            if p.ndim == 2:
                p = p.mean(1) if idx is None else p[:, idx].mean(1)
            each.append(_metrics(g, p))
        return {k: float(np.mean([e[k] for e in each])) for k in METRICS}

    point = mean_of(None, range(n_rep))
    # the metric of the replicate-mean score (what fqe_baseline.py reports as "mean estimate"); not the headline
    mean_pred = np.mean([p.mean(1) if p.ndim == 2 else p for p in P], axis=0)
    of_mean = _metrics(G.mean(1), mean_pred)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in METRICS}
    dropped = {k: 0 for k in METRICS}
    for _ in range(n_boot):
        reps = rng.integers(0, n_rep, n_rep)
        idx = np.asarray(rng.integers(0, n_start, n_start))
        m = mean_of(idx, reps)
        for k in METRICS:
            if np.isnan(m[k]):
                dropped[k] += 1
            else:
                draws[k].append(m[k])
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    ci = {k: ([float(np.percentile(v, lo)), float(np.percentile(v, hi))] if v else None) for k, v in draws.items()}
    return {"point": point, "ci95": ci, "n_dropped": dropped, "metric_of_replicate_mean": of_mean}


VERDICT_METRICS = ("kappa", "agreement", "false_pass_rate", "false_fail_rate")


def _verdicts(G: np.ndarray, P: np.ndarray) -> dict:
    v = verdict_agreement(G.ravel(), P.ravel())
    return {k: (float("nan") if v[k] is None else float(v[k])) for k in VERDICT_METRICS}


def score_verdicts(gt_pass: np.ndarray, passes: list[np.ndarray], n_boot: int, seed: int,
                   level: float = LEVEL) -> dict:
    """Episode verdicts of one row against physics, over every (policy, start state) episode of the pool.

    ``gt_pass`` and each replicate in ``passes`` are boolean matrices (policies x start states). Point value: mean
    over replicates; interval: the same two-level bootstrap as the ranking metrics (replicates, then start
    states, the same draw for every policy). Kappa is undefined (NaN) when the chance agreement is 1 (both
    sides give one and the same verdict on every episode)."""
    n_rep, n_start = len(passes), gt_pass.shape[1]

    def mean_of(idx: np.ndarray, reps) -> dict:
        each = [_verdicts(gt_pass[:, idx], passes[r][:, idx]) for r in reps]
        return {k: float(np.nanmean([e[k] for e in each])) if any(np.isfinite(e[k]) for e in each)
                else float("nan") for k in VERDICT_METRICS}

    point = mean_of(np.arange(n_start), range(n_rep))
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in VERDICT_METRICS}
    for _ in range(n_boot):
        m = mean_of(np.asarray(rng.integers(0, n_start, n_start)), rng.integers(0, n_rep, n_rep))
        for k in VERDICT_METRICS:
            if np.isfinite(m[k]):
                draws[k].append(m[k])
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    ci = {k: ([float(np.percentile(v, lo)), float(np.percentile(v, hi))] if v else None) for k, v in draws.items()}
    return {"point": {k: (None if np.isnan(v) else v) for k, v in point.items()}, "ci95": ci,
            "n_episodes": int(gt_pass.size)}


def _episode_passes(b: dict, names: list[str], info: dict) -> np.ndarray:
    """Pass matrix (policies x start states) of a baseline file with ``per_start_state`` predictions."""
    st = b["start_states"]
    want = {"env_id": info["env_id"], "first_seed": info["first_seed"], "n": info["n_start_states"]}
    if {k: st.get(k) for k in want} != want:
        raise ValueError(f"{b['source']}: per_start_state is for {st}, the physics truth is {want}")
    pps = b["per_start_state"]
    miss = [n for n in names if n not in pps]
    if miss:
        raise ValueError(f"{b['source']}: no per_start_state values for {miss}")
    if any(len(pps[n]) != info["n_start_states"] for n in names):
        raise ValueError(f"{b['source']}: per_start_state must be finite, one value per start state")
    M = np.array([pps[n] for n in names], dtype=float)
    if not np.all(np.isfinite(M)):
        raise ValueError(f"{b['source']}: per_start_state must be finite, one value per start state")
    return M >= float(b["pass_threshold"]) if b["higher_is_better"] else M <= float(b["pass_threshold"])


def _vector(rep: dict, names: list[str], sign: float, where: str) -> np.ndarray:
    miss = [n for n in names if n not in rep]
    if miss:
        raise ValueError(f"{where}: no score for {miss}")
    v = np.array([rep[n] for n in names], dtype=float)
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{where}: non-finite score")
    return sign * v


def run(resamples: int | None = None, seed: int = SEED, results: Path | None = None) -> dict:
    n_boot = RESAMPLES if resamples is None else resamples
    names, G, W, info = physics_and_model(results)
    builtin, missing = builtin_baselines(results)
    pools = {"all": np.ones(len(names), bool),
             "core": np.array([n not in TRIVIAL_POLICIES for n in names])}

    rows: list[dict[str, Any]] = [{"signal": "world model (headline, large, 20% expert data)", "kind": "world model",
             "source": ", ".join(HEADLINE), "higher_is_better": True, "n_replicates": len(W),
             "description": "imagined final coverage, matched actions, Protocol 1.0", "preds": W,
             "passes": [w >= SUCCESS for w in W]}]
    discovered, ablations = split_budget_variants(discovered_baselines(results))
    missing = missing + ablations
    for b in builtin + discovered:
        sign = 1.0 if b["higher_is_better"] else -1.0
        reps = b["replicates"]
        if not reps:
            raise ValueError(f"{b['source']}: no replicates")
        preds = [_vector(r, names, sign, b["source"]) for r in reps]
        rows.append({"signal": b["signal"], "kind": "rollout-free", "source": b["source"],
                     "higher_is_better": b["higher_is_better"], "n_replicates": len(preds),
                     "description": b["description"], "preds": preds,
                     **({"passes": [_episode_passes(b, names, info)]} if "per_start_state" in b else {})})

    signals = [r["signal"] for r in rows]
    if len(set(signals)) != len(signals):
        raise ValueError(f"two rows share a signal name: {sorted(s for s in signals if signals.count(s) > 1)}")
    out_rows = []
    for i, r in enumerate(rows):
        scored = {pool: score_row(G, r["preds"], keep, n_boot, seed + i) for pool, keep in pools.items()}
        if "passes" in r:
            scored["verdicts"] = score_verdicts(G >= SUCCESS, r["passes"], n_boot, seed + i)
        out_rows.append({k: v for k, v in r.items() if k not in ("preds", "passes")} | scored)
    return {"description": "Rollout-free ranking baselines against the headline world model (issue #429), "
                           "from committed result files only; benchmarks/baselines_table.py",
            "physics": info | {"policies": names, "core": [n for n in names if n not in TRIVIAL_POLICIES]},
            "bootstrap": {"resamples": n_boot, "seed": seed, "level": LEVEL,
                          "levels": "replicates with replacement, then start states with replacement"},
            "verdicts": {"success_coverage": SUCCESS, "episodes": "every (policy, start state) of the full pool",
                         "note": "only rows with episode-level predictions"},
            "rows": out_rows, "not_in_table": missing}


# ----------------------------------------------------------------------------- outputs


def _cell(block: dict, metric: str) -> str:
    p, ci = block["point"][metric], block["ci95"][metric]
    if np.isnan(p):
        return "n/a"
    return f"{p:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else f"{p:.2f}"


def _vcell(block: dict, metric: str) -> str:
    p, ci = block["point"][metric], block["ci95"][metric]
    if p is None:
        return "n/a"
    return f"{p:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else f"{p:.2f}"


def table(res: dict) -> str:
    ph = res["physics"]
    lines = [f"Physics truth: `{ph['env_id']}`, Protocol {ph['protocol']}, {ph['n_start_states']} {ph['split']} "
             f"start states from seed {ph['first_seed']}, {len(ph['policies'])} policies "
             f"({len(ph['core'])} in the core pool). Point value: mean over replicates; brackets: "
             f"{res['bootstrap']['level']:.0%} two-level bootstrap interval "
             f"({res['bootstrap']['resamples']} resamples). MMRV: lower is better.",
             "",
             "| Signal | Closed-loop rollouts | Replicates | Spearman (all) | Spearman (core) | Kendall tau-b (core) "
             "| MMRV (core) | Source |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["rows"]:
        lines.append(f"| {r['signal']} | {'yes' if r['kind'] == 'world model' else 'no'} | {r['n_replicates']} "
                     f"| {_cell(r['all'], 'spearman')} | {_cell(r['core'], 'spearman')} "
                     f"| {_cell(r['core'], 'kendall_tau_b')} | {_cell(r['core'], 'mmrv')} "
                     f"| {', '.join(f'`{s.strip()}`' for s in r['source'].split(','))} |")
    vrows = [r for r in res["rows"] if "verdicts" in r]
    if vrows:
        lines += ["", f"Episode verdicts: an episode passes at final coverage {res['verdicts']['success_coverage']:g} "
                      "(world model: imagined coverage; a classifier: predicted probability at least its "
                      "threshold), over every policy and start state of the pool. Kappa: Cohen's kappa against "
                      "physics; it is 0 when a signal gives the same verdict on every episode.", "",
                  "| Signal | Kappa | Agreement | False-pass rate | False-fail rate |", "| --- | --- | --- | --- | --- |"]
        for r in vrows:
            lines.append(f"| {r['signal']} | " + " | ".join(_vcell(r["verdicts"], k) for k in VERDICT_METRICS) + " |")
    if res["not_in_table"]:
        lines += ["", "Not in the table:", ""]
        lines += [f"- {m['signal']}: {m['reason']}." for m in res["not_in_table"]]
    return "\n".join(lines) + "\n"


def _dump(res: dict) -> str:
    return json.dumps(res, indent=1, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="exit 1 if the JSON or the table is out of date")
    a = p.parse_args(argv)
    res = run()
    new_json = _dump(res)
    doc = DOC.read_text(encoding="utf-8")
    if not BLOCK.search(doc):
        print(f"{DOC} has no <!-- baselines-table --> block")
        return 1
    new_doc = BLOCK.sub(lambda m: m.group(1) + table(res) + m.group(3), doc)
    if a.check:
        stale = [str(f) for f, new in ((OUT, new_json), (DOC, new_doc))
                 if not f.exists() or f.read_text(encoding="utf-8") != new]
        for f in stale:
            print(f"out of date: {f}; run python benchmarks/baselines_table.py")
        return 1 if stale else 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(new_json, encoding="utf-8")
    DOC.write_text(new_doc, encoding="utf-8")
    print(table(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
