# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Run-time estimate before a long run (issue #479).

A short pilot times every policy on the real code path (``evaluate_policy``: physics, world model, policy and
scoring) for one start state at two short horizons. A straight line through the two times gives each policy a
fixed cost (loading the world model and the policy, building the environment) and a cost per episode step.
The estimate for the full run is::

    policy time = fixed + per_step x start states x horizon

and the policies are spread over the worker processes the way ``run_benchmark`` hands them out (each worker
takes the next policy when it finishes one), so the total is the time the last worker finishes.

``python -m modo_sim.bench.fidelity ... --estimate`` and ``modo-eval ... --estimate`` print the estimate and exit;
``--time-limit MINUTES`` warns when the estimate is longer (``fidelity`` uses ``--max-minutes`` as the limit by
default, since a run that hits it stops and has to be resumed).

The clock is a parameter everywhere, so the tests use a fake clock.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import heapq
import time

PILOT_HORIZONS = (5, 15)


@dataclass(frozen=True)
class PolicyTiming:
    """Pilot timing of one policy: ``seconds = fixed_s + per_step_s * episode_steps``."""

    name: str
    fixed_s: float
    per_step_s: float

    def seconds(self, seeds: int, horizon: int) -> float:
        return self.fixed_s + self.per_step_s * seeds * horizon


@dataclass(frozen=True)
class Estimate:
    """The estimated wall time of a run."""

    seconds: float
    per_policy_s: dict[str, float]
    workers: int
    seeds: int
    horizon: int
    pilot_seconds: float = 0.0
    timings: tuple[PolicyTiming, ...] = field(default=(), repr=False)

    @property
    def minutes(self) -> float:
        return self.seconds / 60

    def over(self, limit_minutes: float | None) -> bool:
        return limit_minutes is not None and self.minutes > limit_minutes


def fit_line(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares ``(intercept, slope)`` of ``seconds`` against ``steps``, both clamped at 0.

    With timing noise a fitted intercept or slope can come out slightly negative; a negative fixed cost or cost per
    step is not physical, so it is set to 0 and the other term refitted.
    """
    if len(points) < 2 or len({x for x, _ in points}) < 2:
        raise ValueError("need timings at two different numbers of steps")
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    slope = sum((x - mx) * (y - my) for x, y in points) / sxx
    intercept = my - slope * mx
    if slope < 0:
        return max(0.0, my), 0.0
    if intercept < 0:
        return 0.0, max(0.0, sum(x * y for x, y in points) / sum(x * x for x, _ in points))
    return intercept, slope


def pilot(name: str, run: Callable[[int], object], horizons: Sequence[int] = PILOT_HORIZONS,
          clock: Callable[[], float] = time.perf_counter) -> PolicyTiming:
    """Time ``run(horizon)`` (one start state) at each horizon and fit fixed and per-step costs."""
    points = []
    for h in horizons:
        t0 = clock()
        run(int(h))
        points.append((float(h), clock() - t0))
    fixed, per_step = fit_line(points)
    return PolicyTiming(name, fixed, per_step)


def makespan(costs: Sequence[float], workers: int) -> float:
    """Finish time of ``costs`` handed in order to ``workers`` parallel workers, each taking the next job when free."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    free = [0.0] * min(workers, max(1, len(costs)))
    heapq.heapify(free)
    for c in costs:
        heapq.heappush(free, heapq.heappop(free) + c)
    return max(free)


def estimate_run(timings: Sequence[PolicyTiming], seeds: int, horizon: int, workers: int = 1,
                 pilot_seconds: float = 0.0) -> Estimate:
    per = {t.name: t.seconds(seeds, horizon) for t in timings}
    return Estimate(seconds=makespan(list(per.values()), workers), per_policy_s=per, workers=workers, seeds=seeds,
                    horizon=horizon, pilot_seconds=pilot_seconds, timings=tuple(timings))


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def format_estimate(est: Estimate, limit_minutes: float | None = None) -> str:
    """Readable lines: the total, the slowest policies and, if set, the limit check."""
    lines = [f"Estimated run time: about {_duration(est.seconds)} ({len(est.per_policy_s)} policies x {est.seeds} "
             f"start states x {est.horizon} steps, {est.workers} worker{'s' if est.workers != 1 else ''}); "
             f"from a {_duration(est.pilot_seconds)} pilot on this machine"]
    slow = sorted(est.per_policy_s.items(), key=lambda kv: -kv[1])[:3]
    lines.append("  slowest policies: " + ", ".join(f"{n} {_duration(s)}" for n, s in slow))
    if est.over(limit_minutes):
        lines.append(f"WARNING: the estimate is over the limit of {limit_minutes:g} min")
    elif limit_minutes is not None:
        lines.append(f"  within the limit of {limit_minutes:g} min")
    lines.append("  The estimate excludes ground-truth caching across runs, the bootstrap and other machines' "
                 "speeds; treat it as accurate to a factor of about 1.5.")
    return "\n".join(lines)


def estimate_benchmark(specs: Sequence[tuple], cfg: dict, workers: int = 1,
                       evaluate: Callable[[tuple, dict], object] | None = None,
                       horizons: Sequence[int] = PILOT_HORIZONS,
                       clock: Callable[[], float] = time.perf_counter) -> Estimate:
    """Pilot every policy spec with ``cfg`` (as ``run_benchmark`` builds it) and estimate the full run.

    The pilot uses one start state, no ground-truth cache, no checkpoint and no profiling, so it writes nothing.
    """
    if evaluate is None:
        from modo_sim.bench.fidelity import evaluate_policy as evaluate
    base = {k: v for k, v in cfg.items() if k not in ("checkpoint", "deadline", "profile", "_profile", "seed_list")}
    base.update(seeds=1, gt_cache=None)
    t0 = clock()
    timings = []
    for i, spec in enumerate(specs):
        rows: list = []

        def run(h, spec=spec, i=i, rows=rows):
            rows.append(evaluate(spec, {**base, "horizon": h, "policy_index": i}))
        t = pilot("-".join(str(x) for x in spec), run, horizons, clock)
        name = rows[-1].get("policy") if rows and isinstance(rows[-1], dict) else None
        timings.append(PolicyTiming(str(name), t.fixed_s, t.per_step_s) if name else t)
    return estimate_run(timings, int(cfg["seeds"]), int(cfg["horizon"]), workers, pilot_seconds=clock() - t0)
