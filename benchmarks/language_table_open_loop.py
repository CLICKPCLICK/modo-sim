# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Language-Table real pushes: open-loop k-step error of a state model trained on a disjoint shard (issue #411).

The real Language-Table data has no block poses (``modo_sim.real.language_table``), so the state scored is the
end effector's 2-D position. A ridge model (numpy only) learns the next displacement from the current
displacement and action (``--lags`` past steps of each, so it can learn the robot's lag), trained on one shard and
rolled out open loop on the other: the error after k steps, with the actions only, against two baselines:

- **hold**: the end effector does not move;
- **action**: it moves by exactly the commanded delta each step (the ideal controller).

    python -c "from modo_sim.real.language_table import export_rlds_shard as e; e('lt/train', 'train[:500]'); e('lt/test', 'train[500:700]')"
    python benchmarks/language_table_open_loop.py --train lt/train --test lt/test --out lt_open_loop.json

The two shards are disjoint by construction (different episode ranges). No result is committed yet; the full run
is done separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.real.language_table import effector_arrays, load_npz_folder  # noqa: E402

HORIZONS = (1, 5, 10, 25)


def _features(dx_hist: np.ndarray, a_hist: np.ndarray) -> np.ndarray:
    return np.concatenate([dx_hist.ravel(), a_hist.ravel(), [1.0]])


class RidgeEffector:
    """Next displacement from the last ``lags`` displacements and actions."""

    def __init__(self, lags: int = 2, alpha: float = 1e-4) -> None:
        self.lags, self.alpha = int(lags), float(alpha)
        self.W: np.ndarray | None = None

    def fit(self, episodes: Sequence) -> RidgeEffector:
        X, Y = [], []
        L = self.lags
        for ep in episodes:
            ee, a = effector_arrays(ep)
            dx = np.diff(ee, axis=0)                       # dx[t] = ee[t+1] - ee[t], caused by a[t]
            for t in range(L, len(dx)):
                X.append(_features(dx[t - L:t], a[t - L + 1:t + 1]))
                Y.append(dx[t])
        if not X:
            raise ValueError("no training transitions (episodes too short for the lags)")
        X, Y = np.asarray(X), np.asarray(Y)
        self.W = np.linalg.solve(X.T @ X + self.alpha * np.eye(X.shape[1]), X.T @ Y)
        return self

    def rollout(self, dx_hist: np.ndarray, a_prev: np.ndarray, actions: np.ndarray, start: np.ndarray) -> np.ndarray:
        """Positions after each of ``actions`` (k, 2), from position ``start``, the last ``lags`` displacements
        ``dx_hist`` and the ``lags - 1`` actions before ``actions[0]`` (``a_prev``)."""
        assert self.W is not None
        L = self.lags
        hist = list(np.asarray(dx_hist, float).reshape(-1, 2)[-L:])
        acts = list(np.asarray(a_prev, float).reshape(-1, 2))
        pos, out = np.asarray(start, float).copy(), []
        for a in np.asarray(actions, float):
            acts.append(a)
            d = _features(np.asarray(hist[-L:]), np.asarray(acts[-L:])) @ self.W
            pos = pos + d
            hist.append(d)
            out.append(pos.copy())
        return np.asarray(out)


def evaluate(model: RidgeEffector, episodes: Sequence, horizons: Sequence[int] = HORIZONS,
             stride: int = 5) -> dict[str, Any]:
    """Mean position error (mm) after each horizon, for the model and the two baselines."""
    H = max(horizons)
    L = model.lags
    errs: dict[str, dict[int, list[float]]] = {m: {h: [] for h in horizons} for m in ("model", "hold", "action")}
    for ep in episodes:
        ee, a = effector_arrays(ep)
        dx = np.diff(ee, axis=0)
        for t in range(L, len(ee) - H, stride):
            acts = a[t:t + H]
            pred = model.rollout(dx[t - L:t], a[t - L + 1:t], acts, ee[t])
            ideal = ee[t] + np.cumsum(acts, axis=0)
            for h in horizons:
                true = ee[t + h]
                errs["model"][h].append(float(np.linalg.norm(pred[h - 1] - true)))
                errs["hold"][h].append(float(np.linalg.norm(ee[t] - true)))
                errs["action"][h].append(float(np.linalg.norm(ideal[h - 1] - true)))
    out: dict[str, Any] = {"windows": len(errs["model"][horizons[0]])}
    for m, by_h in errs.items():
        out[m] = {str(h): (1000 * float(np.mean(v)) if v else None) for h, v in by_h.items()}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--lags", type=int, default=2)
    p.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    p.add_argument("--out", type=Path, default=Path("language_table_open_loop.json"))
    a = p.parse_args(argv)
    if a.train.resolve() == a.test.resolve():
        p.error("--train and --test must be different shards")
    train, test = load_npz_folder(a.train), load_npz_folder(a.test)
    model = RidgeEffector(a.lags).fit(train)
    res = {"train_episodes": len(train), "test_episodes": len(test), "lags": a.lags,
           "errors_mm": evaluate(model, test, a.horizons)}
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for m in ("model", "hold", "action"):
        print(m, res["errors_mm"][m])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
