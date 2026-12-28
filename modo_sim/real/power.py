# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""How many real episodes per policy does a Real Protocol claim need? (issue #497)

Real episodes are counted in success or failure, so this models each policy's outcomes as Bernoulli draws with
the policy's true success rate. A **chaos rate** ``c`` adds the irreducible spread of real pushes: an outcome
comes out the other way with probability ``c`` even with the same policy and start (the repeat-push variability
of a noise-floor study). It turns a true rate ``p`` into ``p (1 - c) + (1 - p) c`` and shrinks every difference
between policies by the factor ``1 - 2c``.

Three targets, each a function of episodes per policy ``n``:

* **pairwise**: detect that one policy's success rate is higher than another's, with a two-sided two-proportion
  z-test (pooled variance) at level ``alpha`` and power ``power`` (:func:`pairwise_n`, closed form;
  :func:`pairwise_power_mc` checks it by simulation; :func:`detectable_difference` inverts it);
* **ranking**: the observed success rates of ``P`` policies rank them like their true rates, measured by the
  Spearman correlation between the two (:func:`ranking_curve`, simulation);
* **rate interval**: a 95% interval for one rate (a policy's success rate, or the share of episodes where a world
  model's verdict agrees with the real one) no wider than ``+-h`` (:func:`halfwidth_n`, closed form).

:func:`protocol_table` gives the table in ``docs/benchmark/real-protocol.md``; ``benchmarks/power_analysis.py
--real-protocol`` prints it.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import norm


def with_chaos(p: float | np.ndarray, chaos: float) -> float | np.ndarray:
    """Observed success probability of a policy with true rate ``p`` when outcomes flip with probability ``chaos``."""
    if not 0.0 <= chaos < 0.5:
        raise ValueError("chaos must be in [0, 0.5)")
    return p * (1 - chaos) + (1 - p) * chaos


def pairwise_n(p1: float, p2: float, chaos: float = 0.0, alpha: float = 0.05, power: float = 0.8) -> int:
    """Episodes per policy for a two-sided two-proportion z-test (pooled) to tell rates ``p1`` and ``p2`` apart.

    The usual sample-size formula (e.g. Fleiss, Statistical Methods for Rates and Proportions)::

        n = (z_{1-alpha/2} sqrt(2 pbar qbar) + z_{power} sqrt(p1 q1 + p2 q2))^2 / (p1 - p2)^2

    on the observed rates after chaos, rounded up.
    """
    a, b = float(with_chaos(p1, chaos)), float(with_chaos(p2, chaos))
    if a == b:
        raise ValueError("the two rates are equal: no number of episodes tells them apart")
    pbar = (a + b) / 2
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    n = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(a * (1 - a) + b * (1 - b))) ** 2 / (a - b) ** 2
    return int(math.ceil(n - 1e-9))


def pairwise_power_mc(p1: float, p2: float, n: int, chaos: float = 0.0, alpha: float = 0.05, draws: int = 20000,
                      seed: int = 0) -> float:
    """Share of simulated experiments (``n`` episodes per policy) in which the pooled z-test rejects equal rates."""
    rng = np.random.default_rng(seed)
    a, b = float(with_chaos(p1, chaos)), float(with_chaos(p2, chaos))
    x1 = rng.binomial(n, a, draws) / n
    x2 = rng.binomial(n, b, draws) / n
    pbar = (x1 + x2) / 2
    se = np.sqrt(2 * pbar * (1 - pbar) / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, np.abs(x1 - x2) / se, 0.0)
    return float(np.mean(z > norm.ppf(1 - alpha / 2)))


def detectable_difference(n: int, centre: float = 0.5, chaos: float = 0.0, alpha: float = 0.05,
                          power: float = 0.8) -> float | None:
    """Smallest true difference ``d`` (rates ``centre -+ d/2``) that ``n`` episodes per policy detect; None if no
    difference inside [0, 1] is enough."""
    lo, hi = 1e-6, 2 * min(centre, 1 - centre)
    if pairwise_n(centre - hi / 2, centre + hi / 2, chaos, alpha, power) > n:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if pairwise_n(centre - mid / 2, centre + mid / 2, chaos, alpha, power) <= n:
            hi = mid
        else:
            lo = mid
    return hi


def halfwidth_n(h: float, p: float = 0.5, level: float = 0.95) -> int:
    """Episodes for a normal-approximation interval of a rate ``p`` no wider than ``+-h``: ``z^2 p (1-p) / h^2``."""
    z = norm.ppf(1 - (1 - level) / 2)
    return int(math.ceil(z * z * p * (1 - p) / (h * h) - 1e-9))


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks along the last axis (ties share their mean rank)."""
    order = np.argsort(x, axis=-1, kind="stable")
    r = np.empty_like(x, dtype=float)
    np.put_along_axis(r, order, np.arange(x.shape[-1], dtype=float)[None].repeat(x.shape[0], 0), axis=-1)
    out = r.copy()
    for i in range(x.shape[0]):                      # tie correction, row by row (P is small)
        vals, inv, counts = np.unique(x[i], return_inverse=True, return_counts=True)
        if len(vals) < x.shape[1]:
            sums = np.bincount(inv, weights=r[i])
            out[i] = (sums / counts)[inv]
    return out


def spearman_rows(obs: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row of ``obs`` with ``true`` (tie-aware); 0 for a row with all values equal."""
    ro = _rank(obs)
    rt = _rank(np.asarray(true, float)[None])[0]
    ro_c = ro - ro.mean(1, keepdims=True)
    rt_c = rt - rt.mean()
    den = np.sqrt((ro_c ** 2).sum(1) * (rt_c ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (ro_c * rt_c).sum(1) / den, 0.0)


def ranking_curve(rates: Sequence[float], ns: Sequence[int], chaos: float = 0.0, draws: int = 2000,
                  seed: int = 0) -> dict[int, dict[str, float]]:
    """Per ``n``: median and 10th percentile of the Spearman correlation between observed and true success rates."""
    true = np.asarray(rates, float)
    obs_p = np.asarray(with_chaos(true, chaos))
    rng = np.random.default_rng(seed)
    out = {}
    for n in ns:
        x = rng.binomial(int(n), obs_p, (draws, len(true))) / n
        rho = spearman_rows(x, true)
        out[int(n)] = {"median": float(np.median(rho)), "p10": float(np.percentile(rho, 10))}
    return out


def ranking_n(rates: Sequence[float], target: float = 0.8, stat: str = "p10", chaos: float = 0.0,
              grid: Sequence[int] = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300), draws: int = 2000,
              seed: int = 0) -> int | None:
    """Smallest ``n`` on ``grid`` at which ``stat`` (``median`` or ``p10``) of the Spearman reaches ``target``."""
    curve = ranking_curve(rates, grid, chaos, draws, seed)
    for n in grid:
        if curve[int(n)][stat] >= target:
            return int(n)
    return None


def even_rates(n_policies: int, low: float, high: float) -> list[float]:
    """True success rates spread evenly from ``low`` to ``high``."""
    return [float(x) for x in np.linspace(low, high, n_policies)]


# ------------------------------------------------------------------------------------------------ the table
CHAOS = (0.0, 0.05, 0.1)
PROTOCOL_N = 20


def protocol_table(n_policies: int = 10, protocol_n: int = PROTOCOL_N, chaos: Sequence[float] = CHAOS,
                   draws: int = 2000, seed: int = 0) -> dict:
    """The numbers of the protocol doc's table (deterministic for given arguments)."""
    rows = []
    for d in (0.1, 0.2, 0.3):
        rows.append({"target": f"pairwise: success rates {0.5 - d / 2:.2f} vs {0.5 + d / 2:.2f}",
                     **{f"c{c:g}": pairwise_n(0.5 - d / 2, 0.5 + d / 2, c) for c in chaos}})
    for low, high in ((0.1, 0.9), (0.3, 0.7)):
        rates = even_rates(n_policies, low, high)
        rows.append({"target": f"ranking: {n_policies} policies, rates {low:g} to {high:g}, Spearman >= 0.8 in 90% of runs",
                     **{f"c{c:g}": ranking_n(rates, 0.8, "p10", c, draws=draws, seed=seed) for c in chaos}})
    for h in (0.1, 0.05):
        rows.append({"target": f"one rate (success or verdict agreement) to +-{h:g}, 95% interval",
                     **{f"c{c:g}": halfwidth_n(h) for c in chaos}})
    detect = {f"c{c:g}": detectable_difference(protocol_n, 0.5, c) for c in chaos}
    rank20 = {f"{lo:g}-{hi:g}": {f"c{c:g}": ranking_curve(even_rates(n_policies, lo, hi), [protocol_n], c, draws, seed)
                                 [protocol_n] for c in chaos} for lo, hi in ((0.1, 0.9), (0.3, 0.7))}
    return {"alpha": 0.05, "power": 0.8, "chaos": list(chaos), "n_policies": n_policies, "protocol_n": protocol_n,
            "draws": draws, "seed": seed, "rows": rows, "detectable_at_protocol_n": detect,
            "ranking_at_protocol_n": rank20}


def _cell(v: int | None) -> str:
    return "more than 300" if v is None else str(v)


def table_markdown(t: dict) -> str:
    """The table as Markdown, as it appears in the protocol doc."""
    cs = [f"c{c:g}" for c in t["chaos"]]
    head = "| Target | " + " | ".join(f"chaos {c:g}" for c in t["chaos"]) + " |"
    lines = [head, "| --- | " + " | ".join("---" for _ in cs) + " |"]
    lines += ["| " + r["target"] + " | " + " | ".join(_cell(r[c]) for c in cs) + " |" for r in t["rows"]]
    n = t["protocol_n"]
    det = ", ".join(f"{(t['detectable_at_protocol_n'][c] or float('nan')):.2f} at chaos {c[1:]}" for c in cs)
    lines += ["", f"With the protocol's {n} episodes per policy, the smallest difference in success rate around 0.5 that "
              f"a pair of policies shows (power {t['power']:g}, level {t['alpha']:g}) is {det}."]
    for spread, by_c in t["ranking_at_protocol_n"].items():
        lo, hi = spread.split("-")
        vals = "; ".join(f"chaos {c[1:]}: median {v['median']:.2f}, 10th percentile {v['p10']:.2f}" for c, v in by_c.items())
        lines.append(f"Ranking {t['n_policies']} policies with true rates spread evenly from {lo} to {hi} from {n} "
                     f"episodes each gives a Spearman of {vals}.")
    return "\n".join(lines)
