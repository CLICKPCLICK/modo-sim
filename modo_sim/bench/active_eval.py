# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Active evaluation (issue #469): choose which start states to run in physics to rank policies with few episodes.

A world model has already predicted every (policy, start state) outcome, so physics only has to correct it. After
running every policy from a chosen set of start states, each policy's score is estimated as

    model mean over all start states  +  mean (physics - model) over the start states run so far

(a difference estimator: the model supplies the bulk, physics removes its bias). Which start state to run next is
the question. Three selection rules (``RULES``):

* ``random``: uniformly among those not run yet (the baseline);
* ``disagreement``: the start state where the world model's predictions for the policies spread the most, i.e.
  where the policies are most likely to differ;
* ``uncertainty``: the start state where an ensemble of world models (several training seeds) disagrees the most,
  summed over policies.

``curve`` returns, after each added start state, the Spearman correlation between the estimated scores and the
physics ranking over *all* start states (an estimate that ties every policy counts as 0). Every start state costs one
physics episode per policy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from modo_sim.bench.metrics import spearman

RULES = ("random", "disagreement", "uncertainty")


def order(rule: str, W: Sequence[np.ndarray], candidates: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Order in which ``rule`` runs the ``candidates`` (start-state indices); ``W``: model matrices (policies x
    start states), one per ensemble member (one is enough except for ``uncertainty``)."""
    cand = np.asarray(candidates)
    if rule == "random":
        return rng.permutation(cand)
    M = np.stack([np.asarray(w, float) for w in W])                      # (members, policies, starts)
    if rule == "disagreement":
        score = M.mean(0)[:, cand].std(0)                                   # spread across policies
    elif rule == "uncertainty":
        if len(M) < 2:
            raise ValueError("the uncertainty rule needs at least two world models (an ensemble)")
        score = M[:, :, cand].std(0).sum(0)                                 # member disagreement, summed
    else:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    tie = rng.permutation(len(cand))                                        # random among equal scores
    return cand[np.lexsort((tie, -score))]


def estimate(G: np.ndarray, Wm: np.ndarray, run: np.ndarray) -> np.ndarray:
    """Difference estimate of every policy's mean score from the start states ``run`` so far."""
    base = Wm.mean(1)
    if len(run) == 0:
        return base
    return base + (G[:, run] - Wm[:, run]).mean(1)


def curve(G: np.ndarray, W: Sequence[np.ndarray], rule: str, budget: int, candidates: np.ndarray | None = None,
          seed: int = 0) -> np.ndarray:
    """Spearman with the full-physics ranking after 0, 1, ..., ``budget`` start states chosen by ``rule``."""
    G = np.asarray(G, float)
    Wm = np.mean([np.asarray(w, float) for w in W], 0)
    if G.shape != Wm.shape or G.ndim != 2:
        raise ValueError(f"physics {G.shape} and model {Wm.shape} must both be (policies, start states)")
    cand = np.arange(G.shape[1]) if candidates is None else np.asarray(candidates)
    if not 1 <= budget <= len(cand):
        raise ValueError(f"budget must be between 1 and the {len(cand)} candidate start states")
    truth = G.mean(1)
    seq = order(rule, W, cand, np.random.default_rng(seed))[:budget]
    out = [spearman(truth, estimate(G, Wm, seq[:k])) for k in range(budget + 1)]
    # an estimate that ties every policy carries no ranking information: it counts as 0, not as undefined
    return np.nan_to_num(np.array(out, dtype=float), nan=0.0)


def study(G: np.ndarray, W: Sequence[np.ndarray], budget: int, repeats: int = 200, fraction: float = 0.5,
          rules: Sequence[str] = RULES, seed: int = 0) -> dict:
    """Mean curve and 95% interval per rule over ``repeats`` random candidate pools (``fraction`` of the start
    states each); the truth is always the physics ranking over all start states. The same pools are used for every
    rule, so the rules are compared on the same draws."""
    n = np.asarray(G).shape[1]
    k = max(budget, int(round(fraction * n)))
    rng = np.random.default_rng(seed)
    pools = [np.sort(rng.choice(n, k, replace=False)) for _ in range(repeats)]
    out: dict = {"budget": budget, "repeats": repeats, "candidates_per_repeat": k, "rules": {}}
    for rule in rules:
        C = np.array([curve(G, W, rule, budget, pool, seed=seed + i) for i, pool in enumerate(pools)])
        out["rules"][rule] = {"mean": np.mean(C, 0).tolist(), "lo": np.percentile(C, 2.5, 0).tolist(),
                              "hi": np.percentile(C, 97.5, 0).tolist(), "curves": C}
    if "random" in out["rules"]:
        R = out["rules"]["random"]["curves"]
        for rule in rules:
            if rule == "random":
                continue
            D = out["rules"][rule]["curves"] - R                               # paired on the same pools
            out["rules"][rule]["minus_random"] = {"mean": np.mean(D, 0).tolist(),
                                                  "lo": np.percentile(D, 2.5, 0).tolist(),
                                                  "hi": np.percentile(D, 97.5, 0).tolist()}
    for rule in rules:
        del out["rules"][rule]["curves"]
    return out


__all__ = ["RULES", "curve", "estimate", "order", "study"]
