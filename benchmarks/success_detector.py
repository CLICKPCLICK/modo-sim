# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Learned success detector against the coverage rule on Push-T (issue #438).

Video-model evaluations often judge success with a learned classifier because no rule is available. Push-T has a
rule (the block covers at least 95% of the target), so here we can measure what a learned detector costs.

1. **Data.** Final block poses around the target, drawn from a mixture of near and far offsets. Each pose is
   labelled by the rule (``MujocoBackend.coverage_from_pose``), so no rollout is needed.
2. **Detector.** Logistic regression on simple pose features (distance, its square, angle error terms and their
   products), fitted by Newton's method with a small ridge term. It is deterministic and needs only NumPy. It
   stands in for the small classifiers used on final frames or states.
3. **Agreement.** On held-out poses: accuracy, and false pass and false fail rates against the rule, overall and
   by true coverage band (most mistakes sit near the 0.95 boundary).
4. **Effect on verdicts.** For committed Fidelity results, every episode's physics and imagined verdicts are
   redrawn with the detector's measured error rate in that episode's coverage band. This is done 200 times. The
   result is the expected kappa, false fail rate and agreement against physics, next to the values with the rule.

Outputs are written by this script only: ``research/results/analysis/success_detector.json`` and the generated block
of ``docs/benchmark/success-detector.md``. ``--check`` fails if either is out of date.

    python benchmarks/success_detector.py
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

from modo_sim.bench.verdicts import verdict_agreement  # noqa: E402

RESULTS = ROOT / "research" / "results"
OUT = RESULTS / "analysis" / "success_detector.json"
DOC = ROOT / "docs" / "benchmark" / "success-detector.md"
BLOCK = re.compile(r"(<!-- success-detector -->\n)(.*?)(<!-- /success-detector -->)", re.S)
THRESHOLD = 0.95
BANDS = (0.0, 0.85, 0.9, 0.93, 0.95, 0.97, 1.01)
EXAMPLES = {
    "Oracle (mixed, 30 start states)": "push_t/fidelity_oracle_mixed_30seeds_repeats8_kaggle_run106a.json",
    "Kit world model (mixed, 80 start states)": "push_t/fidelity_wm_kit_mixed_80seeds_p10_kaggle_run89d.json",
    "Best world model (locked test, seed 0)": "push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json",
}


def sample_poses(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` block offsets from the target (dx, dy in metres, dyaw in radians) and their rule coverage."""
    from modo_sim.physics.mujoco_backend import MujocoBackend

    b = MujocoBackend()
    xy, yaw = b.get_target_pose()
    rng = np.random.default_rng(seed)
    scale = rng.choice([0.002, 0.004, 0.008], size=n)        # a mixture: many poses near the boundary
    off = np.column_stack([rng.normal(0, 1, n) * scale, rng.normal(0, 1, n) * scale,
                           rng.normal(0, 1, n) * scale * 12])
    cov = np.array([b.coverage_from_pose(np.asarray(xy) + o[:2], float(yaw + o[2]))[0] for o in off])
    return off, cov


def features(off: np.ndarray) -> np.ndarray:
    d = np.hypot(off[:, 0], off[:, 1]) * 100          # cm
    a = np.abs(np.arctan2(np.sin(off[:, 2]), np.cos(off[:, 2]))) * 180 / np.pi   # degrees
    return np.column_stack([np.ones_like(d), d, d ** 2, a, a ** 2, d * a])


def fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iters: int = 50) -> np.ndarray:
    """Weights of a logistic regression, by Newton's method (deterministic)."""
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-12
    Z = np.column_stack([X[:, :1], (X[:, 1:] - mu) / sd])
    w = np.zeros(Z.shape[1])

    def loss(v: np.ndarray) -> float:
        z = Z @ v
        return float(np.sum(np.logaddexp(0, z) - y * z) + 0.5 * ridge * v @ v)

    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (p - y) + ridge * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + ridge * np.eye(Z.shape[1])
        step = np.linalg.solve(H, g)
        t, base = 1.0, loss(w)
        while loss(w - t * step) > base and t > 1e-6:   # backtracking keeps Newton from overshooting
            t /= 2
        w = w - t * step
        if np.max(np.abs(t * step)) < 1e-10:
            break
    return np.concatenate([[w[0] - np.sum(w[1:] * mu / sd)], w[1:] / sd])


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return (X @ w) > 0


def band_errors(cov: np.ndarray, pred: np.ndarray) -> list[dict[str, Any]]:
    """Per coverage band: how often the detector disagrees with the rule."""
    out = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (cov >= lo) & (cov < hi)
        rule = cov[m] >= THRESHOLD
        out.append({"band": [lo, min(hi, 1.0)], "n": int(m.sum()),
                    "flip_rate": float(np.mean(pred[m] != rule)) if m.any() else None})
    return out


def _flip_prob(c: np.ndarray, bands: list[dict[str, Any]]) -> np.ndarray:
    p = np.zeros_like(c)
    for b in bands:
        lo, hi = b["band"]
        m = (c >= lo) & ((c < hi) | (hi >= 1.0))
        p[m] = b["flip_rate"] or 0.0
    return p


def verdict_effect(rows: list[dict], bands: list[dict[str, Any]], reps: int = 200, seed: int = 0) -> dict[str, Any]:
    """Expected verdict metrics when the detector, with its per-band error rates, judges both physics and imagination."""
    G = np.concatenate([np.asarray(r["gt_final_coverage_per_seed"], float) for r in rows])
    W = np.concatenate([np.asarray(r["wm_final_coverage_per_seed"], float) for r in rows])
    rule = verdict_agreement(G >= THRESHOLD, W >= THRESHOLD)
    rng = np.random.default_rng(seed)
    pg, pw = _flip_prob(G, bands), _flip_prob(W, bands)
    ks, ff, ag = [], [], []
    for _ in range(reps):
        g = (G >= THRESHOLD) ^ (rng.random(G.size) < pg)
        w = (W >= THRESHOLD) ^ (rng.random(W.size) < pw)
        v = verdict_agreement(g, w)
        if v["kappa"] is not None:
            ks.append(v["kappa"])
        if v["false_fail_rate"] is not None:
            ff.append(v["false_fail_rate"])
        ag.append(v["agreement"])
    return {"episodes": int(G.size), "rule": {"kappa": rule["kappa"], "false_fail_rate": rule["false_fail_rate"],
                                               "agreement": rule["agreement"]},
            "detector_mean": {"kappa": float(np.mean(ks)) if ks else None,
                              "false_fail_rate": float(np.mean(ff)) if ff else None,
                              "agreement": float(np.mean(ag))}, "repetitions": reps}


def run(n_train: int = 6000, n_test: int = 6000, results: Path = RESULTS) -> dict[str, Any]:
    off_tr, cov_tr = sample_poses(n_train, seed=1)
    off_te, cov_te = sample_poses(n_test, seed=2)
    w = fit_logistic(features(off_tr), (cov_tr >= THRESHOLD).astype(float))
    pred = predict(w, features(off_te))
    rule = cov_te >= THRESHOLD
    bands = band_errors(cov_te, pred)
    effects = {}
    for label, rel in EXAMPLES.items():
        d = json.loads((results / rel).read_text())
        effects[label] = {"file": rel, **verdict_effect(d["policies"], bands)}
    return _round({"note": "Generated by benchmarks/success_detector.py; do not edit.",
                   "threshold": THRESHOLD, "train_poses": n_train, "test_poses": n_test,
                   "features": ["1", "distance_cm", "distance_cm^2", "angle_deg", "angle_deg^2", "distance*angle"],
                   "weights": w.tolist(),
                   "test": {"rule_pass_rate": float(rule.mean()), "accuracy": float(np.mean(pred == rule)),
                            "false_pass_rate": float(np.mean(pred[~rule])), "false_fail_rate": float(np.mean(~pred[rule]))},
                   "by_coverage_band": bands, "verdict_effect": effects})


def _round(x: Any, digits: int = 4) -> Any:
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, list):
        return [_round(v, digits) for v in x]
    if isinstance(x, dict):
        return {k: _round(v, digits) for k, v in x.items()}
    return x


def table(res: dict[str, Any]) -> str:
    t = res["test"]
    lines = [f"Held-out poses: {res['test_poses']} ({100 * t['rule_pass_rate']:.0f}% pass by the rule). Detector "
             f"accuracy {100 * t['accuracy']:.1f}%, false pass {100 * t['false_pass_rate']:.1f}%, false fail "
             f"{100 * t['false_fail_rate']:.1f}% against the rule.", "",
             "| True coverage | Poses | Detector disagrees with the rule |", "| --- | --- | --- |"]
    for b in res["by_coverage_band"]:
        fr = "n/a" if b["flip_rate"] is None else f"{100 * b['flip_rate']:.1f}%"
        lines.append(f"| {b['band'][0]:.2f} to {b['band'][1]:.2f} | {b['n']} | {fr} |")
    lines += ["", "| Result | Episodes | Kappa (rule) | Kappa (detector) | False fail (rule) | False fail (detector) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for label, e in res["verdict_effect"].items():
        r, d = e["rule"], e["detector_mean"]
        f = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
        lines.append(f"| {label} | {e['episodes']} | {f(r['kappa'])} | {f(d['kappa'])} | {f(r['false_fail_rate'])} | "
                     f"{f(d['false_fail_rate'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--doc", type=Path, default=DOC)
    p.add_argument("--check", action="store_true", help="fail if the JSON or the doc block is out of date")
    a = p.parse_args(argv)
    res = run()
    new_json = json.dumps(res, indent=1, allow_nan=False) + "\n"
    doc = a.doc.read_text(encoding="utf-8")
    if not BLOCK.search(doc):
        print(f"{a.doc} has no <!-- success-detector --> block")
        return 2
    new_doc = BLOCK.sub(lambda m: m.group(1) + table(res) + m.group(3), doc)
    if a.check:
        stale = [str(f) for f, new in ((a.out, new_json), (a.doc, new_doc))
                 if not f.exists() or f.read_text(encoding="utf-8") != new]
        if stale:
            print("out of date: " + ", ".join(stale) + " (run python benchmarks/success_detector.py)")
            return 1
        print("success detector: up to date")
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(new_json, encoding="utf-8")
    a.doc.write_text(new_doc, encoding="utf-8")
    print(json.dumps(res["test"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
