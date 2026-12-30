# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""One implementation per metric (issue #434): the shared helpers equal what they replace, scripts no longer
carry their own copies, and every public metric is exercised by a test."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest

from modo_sim.bench import metrics
from modo_sim.bench.verdicts import _auroc

ROOT = Path(__file__).resolve().parents[1]


def _old_auroc(scores, labels):
    """The implementation verdicts.py used to carry."""
    s = np.asarray(scores, dtype=float).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(allv.size)
    i = 0
    while i < allv.size:
        j = i
        while j + 1 < allv.size and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(allv.size)
    r[order] = ranks
    return float((r[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


@pytest.mark.parametrize("seed", range(20))
def test_verdict_auroc_equals_the_old_implementation(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 60))
    scores = np.round(rng.random(n), 1)            # rounded: many ties
    labels = rng.random(n) < rng.random()
    assert _auroc(scores, labels) == pytest.approx(_old_auroc(scores, labels), abs=1e-12) \
        if _old_auroc(scores, labels) is not None else _auroc(scores, labels) is None


def test_percentile_ci_matches_numpy_and_ignores_nan():
    v = np.random.default_rng(0).normal(size=500)
    assert metrics.percentile_ci(v) == [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    assert metrics.percentile_ci(list(v) + [np.nan, np.inf]) == metrics.percentile_ci(v)
    assert metrics.percentile_ci([np.nan]) is None and metrics.percentile_ci([]) is None
    lo, hi = metrics.percentile_ci(v, level=0.5)
    assert lo == float(np.percentile(v, 25)) and hi == float(np.percentile(v, 75))


@pytest.mark.parametrize("seed", range(10))
def test_spearman_equals_scipy(seed):
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(seed)
    x, y = np.round(rng.random(12), 1), rng.random(12)
    assert metrics.spearman(x, y) == pytest.approx(float(stats.spearmanr(x, y).statistic), abs=1e-12)


def test_scripts_use_the_library_spearman():
    """Benchmark and analysis scripts compute Spearman with modo_sim.bench.metrics, not their own copy."""
    offenders = []
    for folder in ("benchmarks", "scripts", "modo_sim"):
        for f in (ROOT / folder).rglob("*.py"):
            if "real2sim" in f.parts:     # compact one-off calibration scripts, kept as run records
                continue
            text = f.read_text(encoding="utf-8")
            if re.search(r"\bspearmanr\(", text) or re.search(r"^def (spearman|kendall_tau_b|mmrv)\(", text, re.M):
                offenders.append(f.relative_to(ROOT).as_posix())
    assert offenders == ["modo_sim/bench/metrics.py"], offenders


def test_every_public_metric_has_a_test():
    tests = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").glob("test_*.py"))
    untested = [n for n in metrics.__all__ if callable(getattr(metrics, n)) and not re.search(rf"\b{n}\(", tests)]
    assert untested == [], f"add tests for: {untested}"
