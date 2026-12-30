# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Pool diversity report (issue #442): does a policy pool spread in skill and cover several families?

A ranking of world models only means something if the policies they rank differ. This summarises a pool from the
true (physics) scores of a Fidelity result:

* **skill spread and near-ties**, from :func:`modo_sim.bench.metrics.pool_difficulty`;
* **families**: the policy families in the pool (learned checkpoints, scripted planners, references, ...), read
  from the policy names;
* **behaviour distance** (between non-reference policies; ``random`` and ``hold`` are alike by design): for two
  policies, the mean absolute difference of their true final coverage over the
  same start states. Two policies with a small distance behave alike on this task, even if their mean scores
  differ little by chance; a pool full of such pairs gives a ranking little to work with.

``pool_diversity`` returns the numbers and a list of plain-language warnings. The guide
(docs/benchmark/pool-design.md) applies it to the committed pools.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from modo_sim.bench.metrics import NEAR_TIE, pool_difficulty

__all__ = ["FAMILY_PREFIXES", "behaviour_distance", "policy_family", "pool_diversity"]

# name prefix -> family (first match wins)
FAMILY_PREFIXES = (
    ("dp_", "Diffusion Policy"), ("bc_", "behaviour cloning"), ("ppo", "PPO"), ("lerobot", "LeRobot"),
    ("expert", "scripted planner"), ("cem", "shooting planner (CEM)"), ("chase", "chase rule"),
    ("sched", "scheduled-noise planner"), ("mpc", "shooting MPC"), ("gbc", "goal-conditioned BC"),
    ("random", "reference"), ("hold", "reference"),
)
WARN_SINGLE_FAMILY = "only one non-reference family: rankings may not carry over to other kinds of policy"
CLOSE_BEHAVIOUR = 0.02


def policy_family(name: str) -> str:
    """The family of a policy, from its name (``other`` when no known prefix matches)."""
    for prefix, family in FAMILY_PREFIXES:
        if name.startswith(prefix):
            return family
    return "other"


def behaviour_distance(G) -> np.ndarray:
    """(policies x policies) mean absolute difference of true coverage over the same start states."""
    G = np.asarray(G, dtype=float)
    if G.ndim != 2:
        raise ValueError(f"need a (policies, start states) array, got shape {G.shape}")
    return np.abs(G[:, None, :] - G[None, :, :]).mean(-1)


def pool_diversity(rows: list[dict], tie: float = NEAR_TIE, close: float = CLOSE_BEHAVIOUR,
                   n_boot: int = 500, seed: int = 0) -> dict[str, Any]:
    """Diversity of the pool in a Fidelity result's ``rows`` (each with ``policy`` and
    ``gt_final_coverage_per_seed``)."""
    if len(rows) < 2:
        raise ValueError("a pool needs at least two policies")
    names = [r["policy"] for r in rows]
    G = np.array([r["gt_final_coverage_per_seed"] for r in rows], dtype=float)
    diff = pool_difficulty(G, tie=tie, n_boot=n_boot, seed=seed)
    fam = Counter(policy_family(n) for n in names)
    D = behaviour_distance(G)
    core = [x for x, name in enumerate(names) if policy_family(name) != "reference"]
    if len(core) < 2:
        raise ValueError("a pool needs at least two non-reference policies")
    i, j = (np.array(core)[t] for t in np.triu_indices(len(core), 1))   # reference pairs are left out
    d = D[i, j]
    k = int(np.argmin(d))
    out: dict[str, Any] = {
        **diff,
        "families": dict(sorted(fam.items())),
        "n_families": sum(1 for f in fam if f != "reference"),
        "behaviour_distance": {"min": float(d.min()), "median": float(np.median(d)), "max": float(d.max()),
                               "closest_pair": [names[i[k]], names[j[k]]],
                               "close_threshold": close, "close_pairs": int((d < close).sum()),
                               "pairs": int(d.size)},
    }
    warnings = []
    if out["n_families"] <= 1:
        warnings.append(WARN_SINGLE_FAMILY)
    if diff["near_tie_share"] > 0.25:
        warnings.append(f"{100 * diff['near_tie_share']:.0f}% of policy pairs have mean true scores within {tie}: "
                        "their order is decided by noise")
    if out["behaviour_distance"]["close_pairs"]:
        warnings.append(f"{out['behaviour_distance']['close_pairs']} policy pair(s) behave almost alike (mean "
                        f"coverage difference below {close} per start state), e.g. "
                        f"{names[i[k]]} and {names[j[k]]}")
    if diff["true_spread_range"] < 0.3:
        warnings.append(f"the policies' mean true scores span only {diff['true_spread_range']:.2f}")
    out["warnings"] = warnings
    return out
