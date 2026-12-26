# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Do different world models make the same scoring mistakes? (issue #369)

For world models scored on the same policies and start states (the files of the ``mixed-v1`` leaderboard table by
default), this compares their errors, imagined minus true final coverage, pair by pair:

* **per policy**: Pearson correlation of the policies' mean errors;
* **per episode**: Pearson correlation of the errors of every (policy, start state) episode;
* **shared swaps**: of the policy pairs either model puts in the wrong order (physics gap at least ``TIE``), the
  share both get wrong (Jaccard index). With 10 policies few pairs are swapped, so this one is coarse.

Each value has a 95% interval from start states resampled with replacement, the same draw for both models and all
policies. Pairs are then summarised by group: the same training data with different seeds, the same data with a
different model size (the kit's small model and the large model, both on random play), different training data
(random play against random + 20% expert data), and each model against the finite-difference physics oracle (whose
errors come only from the velocity channel). Files must hold the same policies and identical physics scores on every start state, or they are refused.
No new rollouts.

    python benchmarks/error_agreement.py --out research/results/analysis/error_agreement.json
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"
TIE = 0.02
RESAMPLES, SEED = 2000, 0

# The mixed-v1 models, by group. A label names the training data; the seed is the last token.
DEFAULT_MODELS = {
    "oracle_fd": "push_t/fidelity_oracle_mixed_80seeds_v02_kaggle_run79b.json",
    "mix20_s0": "push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_v02_kaggle_run79d.json",
    "mix20_s1": "push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_v02_kaggle_run79e.json",
    "mix20_s2": "push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_v02_kaggle_run83d.json",
    "random_s0": "push_t/fidelity_wm_big_random_s0_mixed_80seeds_v02_kaggle_run86a.json",
    "random_s1": "push_t/fidelity_wm_big_random_s1_mixed_80seeds_v02_kaggle_run86b.json",
    "kit": "push_t/fidelity_wm_kit_mixed_80seeds_p10_kaggle_run89d.json",
}


def load(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    p = Path(path)
    rows = json.loads((p if p.exists() else RESULTS / p).read_text(encoding="utf-8"))["policies"]
    return ([r["policy"] for r in rows], np.array([r["gt_final_coverage_per_seed"] for r in rows], float),
            np.array([r["wm_final_coverage_per_seed"] for r in rows], float))


def aligned(models: dict[str, tuple[list[str], np.ndarray, np.ndarray]]) -> tuple[list[str], np.ndarray, dict]:
    """Common policy order, the shared physics scores, and each model's imagined scores in that order.

    Refuses files whose policies differ or whose physics scores differ on any start state (not the same episodes).
    """
    names0, G0, _ = next(iter(models.values()))
    order = sorted(names0)
    G = G0[[names0.index(n) for n in order]]
    W = {}
    for label, (names, Gm, Wm) in models.items():
        if sorted(names) != order:
            raise ValueError(f"{label}: other policies than the first file")
        idx = [names.index(n) for n in order]
        if Gm.shape != G.shape or not np.array_equal(Gm[idx], G):
            raise ValueError(f"{label}: physics scores differ from the first file, so not the same episodes")
        W[label] = Wm[idx]
    return order, G, W


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.ravel(a), np.ravel(b)
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def swapped(g: np.ndarray, w: np.ndarray, tie: float = TIE) -> set[tuple[int, int]]:
    """Policy pairs (i, j), i better in physics by at least ``tie``, that the model orders the other way."""
    return {(i, j) if g[i] > g[j] else (j, i) for i, j in combinations(range(len(g)), 2)
            if abs(g[i] - g[j]) >= tie and (g[i] - g[j]) * (w[i] - w[j]) < 0}


def _jaccard(a: set, b: set) -> float:
    return float("nan") if not (a | b) else len(a & b) / len(a | b)


def pair_stats(G: np.ndarray, Wa: np.ndarray, Wb: np.ndarray, idx: np.ndarray | None = None) -> dict:
    if idx is not None:
        G, Wa, Wb = G[:, idx], Wa[:, idx], Wb[:, idx]
    Ea, Eb = Wa - G, Wb - G
    g = G.mean(1)
    return {"per_policy": _pearson(Ea.mean(1), Eb.mean(1)), "per_episode": _pearson(Ea, Eb),
            "shared_swaps": _jaccard(swapped(g, Wa.mean(1)), swapped(g, Wb.mean(1)))}


def compare(G: np.ndarray, Wa: np.ndarray, Wb: np.ndarray, resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    point = pair_stats(G, Wa, Wb)
    rng = np.random.default_rng(seed)
    n = G.shape[1]
    boots: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(resamples):
        b = pair_stats(G, Wa, Wb, rng.integers(0, n, n))
        for k, v in b.items():
            if np.isfinite(v):
                boots[k].append(v)
    out = {}
    for k, v in point.items():
        lo, hi = (np.quantile(boots[k], [0.025, 0.975]) if boots[k] else (None, None))
        out[k] = {"value": None if not np.isfinite(v) else v, "lo": None if lo is None else float(lo),
                  "hi": None if hi is None else float(hi), "n_dropped": resamples - len(boots[k])}
    return out


# Training data and model of the default labels; other labels: ``name_sN`` is model ``name``, trained on ``name``.
DATA = {"kit": ("random", "small")}


def _data_model(label: str) -> tuple[str, str]:
    if label in DATA:
        return DATA[label]
    m = re.fullmatch(r"(.+)_s\d+", label)
    base = m.group(1) if m else label
    return base, "large"


def group_of(a: str, b: str) -> str:
    if "oracle_fd" in (a, b):
        return "against the finite-difference oracle"
    (da, ma), (db, mb) = _data_model(a), _data_model(b)
    if da != db:
        return "different training data"
    return "same data, different seeds" if ma == mb else "same data, different model size"


def analyse(files: dict[str, str], resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    order, G, W = aligned({k: load(v) for k, v in files.items()})
    errors = {k: (w - G).mean(1) for k, w in W.items()}
    pairs = {}
    for a, b in combinations(files, 2):
        pairs[f"{a} vs {b}"] = {"group": group_of(a, b), **compare(G, W[a], W[b], resamples, seed)}
    groups: dict[str, dict] = {}
    for p in pairs.values():
        g = groups.setdefault(p["group"], {"n_pairs": 0, "per_policy": [], "per_episode": [], "shared_swaps": []})
        g["n_pairs"] += 1
        for k in ("per_policy", "per_episode", "shared_swaps"):
            if p[k]["value"] is not None:
                g[k].append(p[k]["value"])
    summary = {k: {"n_pairs": v["n_pairs"], **{m: (float(np.mean(v[m])) if v[m] else None)
                                             for m in ("per_policy", "per_episode", "shared_swaps")}}
               for k, v in groups.items()}
    return {"description": "Correlation of world models' scoring errors (imagined minus true final coverage) on the "
                           "same policies and start states, per policy and per episode, and the share of wrongly "
                           "ordered policy pairs they have in common; 95% intervals from start states resampled "
                           "jointly. Group values are means over the pairs in the group.",
            "files": files, "policies": order, "n_start_states": int(G.shape[1]), "tie": TIE,
            "resamples": resamples, "seed": seed,
            "mean_error_per_policy": {k: dict(zip(order, map(float, v))) for k, v in errors.items()},
            "pairs": pairs, "groups": summary}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", action="append", default=[], metavar="LABEL=FILE",
                   help="a model to compare (default: the mixed-v1 models); repeat")
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    files = dict(m.split("=", 1) for m in a.model) if a.model else DEFAULT_MODELS
    res = analyse(files, a.resamples, a.seed)
    for g, s in res["groups"].items():
        print(f"{g:40s} {s['n_pairs']:2d} pairs  per-policy r {s['per_policy']:.2f}  per-episode r {s['per_episode']:.2f}"
              f"  shared swaps {s['shared_swaps'] if s['shared_swaps'] is None else round(s['shared_swaps'], 2)}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
