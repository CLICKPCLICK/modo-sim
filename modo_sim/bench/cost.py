# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""What one imagined episode costs, next to how well a world model judges policies (issue #477).

**Wall clock.** ``measure`` runs a short Fidelity Benchmark with the profiler on (``modo_sim.bench.profiling``,
the same code path as ``fidelity.py --profile``) and divides the time spent on the world model's side by the
number of imagined episodes. That side is the world model's own calls, reading poses from frames and the rest of
the imagined rollout loop; the policy's calls are left out because they cost the same whichever evaluator
judges the policy. The same run gives the physics side per ground-truth episode (MuJoCo stepping, rendering,
observations, the rollout loop) as the reference cost of not using a world model at all. Seconds describe the
machine that ran them (recorded with the result), not the model.

**FLOPs.** ``flops_per_step`` runs the world model on a few start states under PyTorch's FLOP counter
(``torch.utils.flop_counter.FlopCounterMode``) and divides by the steps. It counts the PyTorch operations of
``reset`` and ``step``; a model that computes in numpy or MuJoCo (the physics oracle, the copier, the ridge and
k-NN models) has nothing to count, and its FLOPs are reported as ``None`` rather than 0.

**Frontier.** A model is on the cost-accuracy frontier when no other model is at most as expensive and at least
as faithful, and strictly better in one of the two (``frontier``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

IMAGINED = ("world_model", "pose_reading", "imagined_loop")
PHYSICS = ("physics_step", "rendering", "observation", "ground_truth_loop")


def costs_from_profile(profile: dict, n_policies: int, seeds: int, horizon: int) -> dict:
    """Seconds per imagined episode and per world-model step, and per physics episode, from ``summary.profile``."""
    if n_policies < 1 or seeds < 1 or horizon < 1:
        raise ValueError("need at least one policy, start state and step")
    comp = profile.get("components", {})

    def secs(names) -> float:
        return float(sum(comp.get(n, {}).get("seconds", 0.0) for n in names))

    episodes = n_policies * seeds
    imagined = secs(IMAGINED)
    rolled = int(profile.get("ground_truth", {}).get("rolled_out", episodes))
    return {"imagined_episodes": episodes, "seconds_per_imagined_episode": imagined / episodes,
            "seconds_per_imagined_step": imagined / (episodes * horizon),
            "world_model_seconds_per_step": secs(("world_model",)) / (episodes * horizon),
            "physics_episodes": rolled,
            "seconds_per_physics_episode": (secs(PHYSICS) / rolled) if rolled else None,
            "machine": profile.get("machine"), "workers": profile.get("workers"), "batch": profile.get("batch")}


def measure(world_model: str, seeds: int = 5, horizon: int = 150, expert_eps: Sequence[float] = (0.0, 0.5),
            first_seed: int = 200_000, batch: bool = False) -> dict:
    """Profile a short benchmark run of ``world_model`` on CPU and return ``costs_from_profile`` of it.

    The pool is the scripted planner at ``expert_eps`` plus random and hold: nothing to download, and the
    world model's cost per step does not depend on which policy sends the actions."""
    from modo_sim.bench.fidelity import run_benchmark

    res = run_benchmark(world_model, expert_eps=list(expert_eps), references=True, seeds=seeds, horizon=horizon,
                        first_seed=first_seed, bootstrap=0, verbose=False, profile=True, batch=batch)
    n = len(res["policies"])
    return {**costs_from_profile(res["summary"]["profile"], n, seeds, horizon),
            "setting": {"seeds": seeds, "horizon": horizon, "first_seed": first_seed, "batch": batch,
                        "policies": [r["policy"] for r in res["policies"]]}}


def flops_per_step(world_model: str, steps: int = 20, starts: int = 2, first_seed: int = 200_000) -> float | None:
    """PyTorch FLOPs per imagined step (``reset`` included, spread over the steps); ``None`` if none were counted."""
    from torch.utils.flop_counter import FlopCounterMode

    from modo_sim.bench.policies import make_policy
    from modo_sim.bench.protocol import run_ground_truth
    from modo_sim.bench.world_model_api import load_world_model

    if steps < 1 or starts < 1:
        raise ValueError("need at least one step and one start state")
    wm = load_world_model(world_model)
    k = max(1, int(getattr(wm, "context", 1)))
    total = 0
    for i in range(starts):
        # the context the benchmark would hand over, and the executed actions of a random policy to feed it
        states, frames, _, deltas, _ = run_ground_truth(make_policy(("random",)), first_seed + i, k - 1 + steps, k,
                                                        n_frames=k)
        with FlopCounterMode(display=False) as fc:
            wm.reset(frames[:k], deltas[:k - 1], states[:k])
            for a in deltas[k - 1:k - 1 + steps]:
                wm.step(np.asarray(a, np.float32))
        total += fc.get_total_flops()
    return None if total == 0 else total / (starts * steps)


def frontier(points: Sequence[dict], cost: str = "cost", score: str = "fidelity") -> list[bool]:
    """For each point, whether it is on the frontier: lower ``cost`` is better, higher ``score`` is better."""
    flags = []
    for i, p in enumerate(points):
        dominated = any(j != i and q[cost] <= p[cost] and q[score] >= p[score]
                        and (q[cost] < p[cost] or q[score] > p[score]) for j, q in enumerate(points))
        flags.append(not dominated)
    return flags


def alt_text(points: Sequence[dict], xlabel: str, ylabel: str) -> str:
    """A text description of the frontier plot, for readers who cannot see it."""
    on = [p for p, f in zip(points, frontier(points)) if f]
    on.sort(key=lambda p: p["cost"])
    names = ", ".join(f"{p['label']} ({p['cost']:.3g}, {p['fidelity']:.2f})" for p in on)
    return (f"Scatter plot of {len(points)} world models: {xlabel} on a logarithmic x axis against {ylabel} on "
            f"the y axis. The frontier, from cheapest to most expensive, is: {names}.")


def plot(points: Sequence[dict], path: str | Path, xlabel: str, ylabel: str) -> str:
    """Save the frontier plot to ``path`` and return its alt text."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not points:
        raise ValueError("nothing to plot")
    flags = frontier(points)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for p, f in zip(points, flags):
        ax.scatter(p["cost"], p["fidelity"], s=40, color="#1f6feb" if f else "#9aa4ae", zorder=3)
        ax.annotate(p["label"], (p["cost"], p["fidelity"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    on = sorted((p for p, f in zip(points, flags) if f), key=lambda p: p["cost"])
    ax.step([p["cost"] for p in on], [p["fidelity"] for p in on], where="post", color="#1f6feb", lw=1, zorder=2)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return alt_text(points, xlabel, ylabel)


__all__ = ["costs_from_profile", "flops_per_step", "frontier", "measure", "plot", "alt_text"]
