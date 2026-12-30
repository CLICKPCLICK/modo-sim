# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Failure clustering (issue #436): which start states fool every world model, and what do they have in common?

Reads the committed Fidelity results of one track (by default the Push-T mixed pool on the 80 dev start states,
Protocol 1.0) and keeps the learned world models (files ``fidelity_wm_*``; physics oracles are left out). For
every start state it counts:

* the **error rate**: the share of (model, policy) episodes whose pass/fail verdict differs from physics;
* **fooled-all pairs**: the policies whose verdict on that start state every model gets wrong;
* the true pass rate, from physics.

Each start state is described by its initial scene, rebuilt from its seed: the T block's distance to the goal and
its angle error, its position, the pusher's distance to the block and the initial coverage. The script reports the
rank correlation of each feature with the error rate and groups the start states into three clusters (k-means on
standardised features, seed 0), ordered by error rate. It also draws the first frame of the six hardest start
states.

Outputs are written by this script only: ``research/results/analysis/failure_clustering.json``, the generated
block of ``docs/benchmark/failure-clustering.md`` and ``docs/assets/failure_clustering_hardest.png``.
``--check`` fails if the JSON or the doc block is out of date (the image is not compared: renders differ slightly
between machines).

    python benchmarks/failure_clustering.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.metrics import spearman  # noqa: E402

RESULTS = ROOT / "research" / "results"
OUT = RESULTS / "analysis" / "failure_clustering.json"
DOC = ROOT / "docs" / "benchmark" / "failure-clustering.md"
IMAGE = ROOT / "docs" / "assets" / "failure_clustering_hardest.png"
BLOCK = re.compile(r"(<!-- failure-clustering -->\n)(.*?)(<!-- /failure-clustering -->)", re.S)
SUCCESS = 0.95
FEATURES = ("t_goal_distance_cm", "t_angle_error_deg", "t_x_cm", "t_y_cm", "pusher_t_distance_cm",
            "initial_coverage")
TRACK: dict[str, Any] = {"env_id": "ModoPushT-v0", "first_seed": 200000, "seeds": 80, "protocol": "1.0", "n_policies": 10}


def track_files(results: Path = RESULTS, track: Mapping[str, Any] = TRACK) -> list[Path]:
    """The learned world models' result files of the track, sorted by name."""
    out = []
    for f in sorted((results / "push_t").glob("fidelity_wm_*.json")):
        s = json.loads(f.read_text()).get("summary", {})
        if all(s.get(k) == v for k, v in track.items()):
            out.append(f)
    return out


def shared_physics(files: Sequence[Path]) -> tuple[list[Path], list[str]]:
    """The largest group of files with the same pool and the same physics outcomes, and the names left out.

    A start state's verdicts can only be compared across models scored against the same physics rollouts; files
    from another physics run (another machine or MuJoCo build gives other chaotic outcomes) are left out.
    """
    groups: dict[bytes, list[Path]] = {}
    for f in files:
        rows = json.loads(f.read_text())["policies"]
        gt = np.array([r["gt_final_coverage_per_seed"] for r in rows], float) >= SUCCESS
        key = json.dumps([r["policy"] for r in rows]).encode() + gt.tobytes()
        groups.setdefault(key, []).append(f)
    if not groups:
        return [], []
    best = max(groups.values(), key=lambda g: (len(g), [x.name for x in g]))
    return best, sorted(f.name for f in files if f not in best)


def verdict_errors(files: Sequence[Path]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Policies, physics pass matrix (policies x start states) and wrong-verdict array (models x policies x states)."""
    gt_pass: np.ndarray | None = None
    wrong: list[np.ndarray] = []
    policies: list[str] | None = None
    for f in files:
        rows = json.loads(f.read_text())["policies"]
        names = [r["policy"] for r in rows]
        gt = np.array([r["gt_final_coverage_per_seed"] for r in rows], float) >= SUCCESS
        wm = np.array([r["wm_final_coverage_per_seed"] for r in rows], float) >= SUCCESS
        if policies is None:
            policies, gt_pass = names, gt
        elif gt_pass is None or names != policies or not np.array_equal(gt, gt_pass):
            raise ValueError(f"{f.name}: another pool or other physics outcomes than {files[0].name}")
        wrong.append(gt != wm)
    if policies is None or gt_pass is None:
        raise ValueError("no result files for the track")
    return policies, gt_pass, np.array(wrong)


def scene_features(seed: int, env_id: str = "ModoPushT-v0") -> dict[str, float]:
    """The initial scene of a start state, from its seed."""
    import gymnasium as gym

    import modo_sim  # noqa: F401  (registers the environments)

    env = gym.make(env_id, obs_mode="state").unwrapped
    obs, info = env.reset(seed=seed)
    env.close()
    s = np.asarray(obs, float) if not isinstance(obs, dict) else np.asarray(obs["state"], float)
    return {"t_goal_distance_cm": 100 * float(info["pos_distance"]),
            "t_angle_error_deg": float(np.degrees(abs(info["angle_error"]))),
            "t_x_cm": 100 * float(s[4]), "t_y_cm": 100 * float(s[5]),
            "pusher_t_distance_cm": 100 * float(np.hypot(s[0] - s[4], s[1] - s[5])),
            "initial_coverage": float(info["coverage"])}


def kmeans(X: np.ndarray, k: int = 3, seed: int = 0, iters: int = 100) -> np.ndarray:
    """Plain k-means (k-means++ start) on the rows of ``X``; returns the cluster of each row."""
    rng = np.random.default_rng(seed)
    centres = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = np.min([((X - c) ** 2).sum(1) for c in centres], axis=0)
        centres.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.array(centres)
    lab = np.zeros(len(X), int)
    for _ in range(iters):
        new = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(2), 1)
        if np.array_equal(new, lab) and _ > 0:
            break
        lab = new
        C = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
    return lab


def analyse(files: Sequence[Path], features: Mapping[int, Mapping[str, float]], first_seed: int, k: int = 3) -> dict:
    policies, gt_pass, wrong = verdict_errors(files)
    n_models, _, n_states = wrong.shape
    err = wrong.mean(axis=(0, 1))                                   # per start state
    fooled_all = wrong.all(axis=0)                                  # policies x states
    seeds = [first_seed + i for i in range(n_states)]
    F = np.array([[features[s][f] for f in FEATURES] for s in seeds])
    Z = (F - F.mean(0)) / (F.std(0) + 1e-12)
    lab = kmeans(Z, k)
    order = np.argsort([-err[lab == j].mean() for j in range(k)])   # cluster 0 = highest error rate
    remap = {int(old): new for new, old in enumerate(order)}
    lab = np.array([remap[int(x)] for x in lab])
    states: list[dict[str, Any]] = [{"seed": s, "error_rate": float(err[i]), "fooled_all_policies": [policies[p] for p in
               np.flatnonzero(fooled_all[:, i])], "true_pass_rate": float(gt_pass[:, i].mean()),
               "cluster": int(lab[i]), **{f: float(features[s][f]) for f in FEATURES}}
              for i, s in enumerate(seeds)]
    clusters = []
    for j in range(k):
        m = lab == j
        clusters.append({"cluster": j, "start_states": int(m.sum()), "error_rate": float(err[m].mean()),
                         "true_pass_rate": float(gt_pass[:, m].mean()),
                         "fooled_all_pairs": int(fooled_all[:, m].sum()),
                         "feature_means": {f: float(F[m, i].mean()) for i, f in enumerate(FEATURES)}})
    corr = {f: spearman(F[:, i], err) for i, f in enumerate(FEATURES)}
    pass_corr = spearman(gt_pass.mean(0), err)
    hardest = sorted(states, key=lambda r: (-float(r["error_rate"]), int(r["seed"])))[:6]
    return {"models": [f.name for f in files], "policies": policies, "start_states": n_states,
            "episodes_per_model": int(wrong.shape[1] * n_states), "mean_error_rate": float(err.mean()),
            "fooled_all_pairs": int(fooled_all.sum()),
            "fooled_all_by_policy": {p: int(fooled_all[i].sum()) for i, p in enumerate(policies)},
            "feature_vs_error_spearman": corr, "true_pass_rate_vs_error_spearman": pass_corr, "clusters": clusters,
            "hardest": [r["seed"] for r in hardest], "states": states}


def _round(x: Any) -> Any:
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


def table(res: Mapping[str, Any]) -> str:
    names = {"t_goal_distance_cm": "T to goal (cm)", "t_angle_error_deg": "T angle error (deg)",
             "pusher_t_distance_cm": "pusher to T (cm)", "initial_coverage": "initial coverage"}
    lines = [f"{len(res['models'])} learned world models, {res['start_states']} start states, "
             f"{len(res['policies'])} policies. Mean verdict error rate per start state: {res['mean_error_rate']:.2f}. "
             f"(policy, start state) pairs that every model gets wrong: {res['fooled_all_pairs']} of "
             f"{len(res['policies']) * res['start_states']}.", "",
             "| Cluster | Start states | Error rate | True pass rate | Fooled-all pairs | "
             + " | ".join(names.values()) + " |", "| --- " * (5 + len(names)) + "|"]
    for c in res["clusters"]:
        fm = c["feature_means"]
        lines.append(f"| {c['cluster']} | {c['start_states']} | {c['error_rate']:.2f} | {c['true_pass_rate']:.2f} | "
                     f"{c['fooled_all_pairs']} | " + " | ".join(f"{fm[f]:.2f}" for f in names) + " |")
    corr = res["feature_vs_error_spearman"]
    lines += ["", "Rank correlation of each start-state feature with the error rate: "
              + ", ".join(f"{f} {corr[f]:+.2f}" for f in FEATURES) + "; with the start state's true pass rate: "
              f"{res['true_pass_rate_vs_error_spearman']:+.2f}. Most verdict errors are false fails, so start states "
              "where physics succeeds more often have more errors to make.", "",
              "Policies with the most fooled-all pairs: " + ", ".join(
                  f"{p} {n}" for p, n in sorted(res["fooled_all_by_policy"].items(), key=lambda x: -x[1])[:3]) + ".",
              "", "Hardest start states (seeds): " + ", ".join(str(s) for s in res["hardest"]) + ".", ""]
    return "\n".join(lines)


def draw(seeds: Sequence[int], out: Path, env_id: str = "ModoPushT-v0") -> None:
    """The first frame of each start state, side by side, with its seed underneath."""
    import gymnasium as gym
    from PIL import Image, ImageDraw

    import modo_sim  # noqa: F401

    frames = []
    for s in seeds:
        env = gym.make(env_id, obs_mode="rgb_state").unwrapped
        obs, _ = env.reset(seed=s)
        env.close()
        frames.append(Image.fromarray(np.asarray(obs["rgb"], np.uint8)).resize((192, 192)))
    canvas = Image.new("RGB", (192 * len(frames), 216), "white")
    d = ImageDraw.Draw(canvas)
    for i, (f, s) in enumerate(zip(frames, seeds)):
        canvas.paste(f, (192 * i, 0))
        d.text((192 * i + 70, 198), str(s), fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def run(results: Path = RESULTS) -> dict:
    files, left_out = shared_physics(track_files(results))
    first, n = int(TRACK["first_seed"]), int(TRACK["seeds"])
    seeds = range(first, first + n)
    feats = {s: scene_features(s) for s in seeds}
    return _round({"description": "Start states that fool the learned world models (issue #436); "
                                  "benchmarks/failure_clustering.py, committed result files only",
                   "track": TRACK, "success_coverage": SUCCESS, "clustering": {"method": "k-means", "k": 3, "seed": 0,
                                                                              "features": list(FEATURES)},
                   "left_out_other_physics": left_out,
                   **analyse(files, feats, TRACK["first_seed"])})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--doc", type=Path, default=DOC)
    p.add_argument("--image", type=Path, default=IMAGE)
    p.add_argument("--check", action="store_true", help="fail if the JSON or the doc block is out of date")
    a = p.parse_args(argv)
    res = run(a.results)
    new_json = json.dumps(res, indent=1, allow_nan=False) + "\n"
    doc = a.doc.read_text(encoding="utf-8")
    if not BLOCK.search(doc):
        print(f"{a.doc} has no <!-- failure-clustering --> block")
        return 2
    new_doc = BLOCK.sub(lambda m: m.group(1) + table(res) + m.group(3), doc)
    if a.check:
        stale = [str(f) for f, new in ((a.out, new_json), (a.doc, new_doc))
                 if not f.exists() or f.read_text(encoding="utf-8") != new]
        if stale:
            print("out of date: " + ", ".join(stale) + " (run python benchmarks/failure_clustering.py)")
            return 1
        print("failure clustering: up to date")
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(new_json, encoding="utf-8")
    a.doc.write_text(new_doc, encoding="utf-8")
    draw(res["hardest"], a.image)
    print(f"{len(res['models'])} models, {res['start_states']} start states -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
