# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Typed access to Fidelity result files (issue #482).

    from modo_sim.results import load_result

    r = load_result("research/results/push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json")
    r.summary.spearman, r.summary.metric("core.mmrv"), r.summary.protocol_version
    for p in r.policies:
        print(p.name, p.gt_final_coverage, p.wm_final_coverage, p.gap)
    for e in r.policy("expert").episodes():
        print(e.start_state, e.gt_final_coverage, e.gt_passed(r.summary.success_coverage))

A Fidelity result file is the JSON written by ``modo-eval`` and ``modo_sim.bench.fidelity``: a ``summary`` object
and a ``policies`` list with one row per policy (``docs/benchmark/result-file.md`` explains every field). The
loader checks the layout and the protocol version, then wraps the file in frozen dataclasses: :class:`Summary`,
:class:`PolicyRecord` and :class:`Episode`. The classes only read the file. Every object keeps the JSON it came
from in ``raw``, so fields that have no attribute (optional analyses, new fields) stay reachable.

Protocol check: a file whose ``protocol`` or ``protocol_version`` this release does not know (for example a file
written by a newer modo-sim) raises :class:`ProtocolVersionError`, and so does a file whose two fields disagree.
``load_result(path, protocols=("1.0",))`` also refuses files of any other protocol version, which keeps results
from different protocols out of one comparison. Files from before ``protocol_version`` was recorded get the
version their protocol name maps to.

The loader imports neither PyTorch nor MuJoCo, so it works on a plain ``pip install modo-sim``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from modo_sim.bench.constants import PROTOCOL_VERSION
from modo_sim.bench.metrics import SUCCESS_COVERAGE, TASK_SUCCESS_COVERAGE

__all__ = ["Episode", "FidelityResult", "PolicyRecord", "ProtocolVersionError", "ResultFormatError", "Summary",
           "iter_results", "load_result", "parse_result"]

# summary metrics with an attribute on Summary (all optional: older files lack some)
SUMMARY_METRICS = ("spearman", "pearson", "kendall_tau_b", "pairwise_agreement", "pairwise_agreement_tol0.02",
                   "mmrv", "mean_abs_gap")
KNOWN_PROTOCOL_VERSIONS = frozenset(PROTOCOL_VERSION.values())


class ResultFormatError(ValueError):
    """The JSON is not a push-task Fidelity result file (wrong layout or invalid rows)."""


class ProtocolVersionError(ResultFormatError):
    """The file's protocol is unknown to this release, inconsistent, or not one of the requested versions."""


def _number(x: Any) -> float | None:
    """A JSON number as float (None for null, non-numbers and booleans). NaN stays NaN."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x)


def _numbers(x: Any, where: str) -> tuple[float, ...] | None:
    if x is None:
        return None
    if not isinstance(x, list) or any(_number(v) is None for v in x):
        raise ResultFormatError(f"{where} must be a list of numbers")
    return tuple(float(v) for v in x)


def _mean(xs: tuple[float, ...]) -> float:
    return math.fsum(xs) / len(xs)


@dataclass(frozen=True)
class Episode:
    """One start state of one policy: the physics (``gt``) and imagined (``wm``) final coverage."""

    policy: str
    index: int                  # position in the per-start-state lists
    start_state: int | None     # first_seed + index, None if the file does not record first_seed
    gt_final_coverage: float
    wm_final_coverage: float

    @property
    def gap(self) -> float:
        """Imagined minus physics final coverage (positive: the world model is optimistic)."""
        return self.wm_final_coverage - self.gt_final_coverage

    def gt_passed(self, threshold: float = SUCCESS_COVERAGE) -> bool:
        """Whether the episode succeeds in physics (final coverage at or above ``threshold``)."""
        return self.gt_final_coverage >= threshold

    def wm_passed(self, threshold: float = SUCCESS_COVERAGE) -> bool:
        """Whether the episode succeeds in imagination."""
        return self.wm_final_coverage >= threshold


@dataclass(frozen=True)
class PolicyRecord:
    """One row of ``policies``."""

    name: str
    gt_final_coverage: float
    wm_final_coverage: float
    gt_max_coverage: float | None
    wm_max_coverage: float | None
    gt_final_coverage_per_seed: tuple[float, ...] | None
    wm_final_coverage_per_seed: tuple[float, ...] | None
    first_seed: int | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def gap(self) -> float:
        """Imagined minus physics mean final coverage."""
        return self.wm_final_coverage - self.gt_final_coverage

    @property
    def n_episodes(self) -> int | None:
        """Number of start states with per-episode scores (None if the file stores only means)."""
        return None if self.gt_final_coverage_per_seed is None else len(self.gt_final_coverage_per_seed)

    def episodes(self) -> list[Episode]:
        """The per-start-state records; empty if the file stores only the means."""
        gt, wm = self.gt_final_coverage_per_seed, self.wm_final_coverage_per_seed
        if gt is None or wm is None:
            return []
        return [Episode(self.name, i, None if self.first_seed is None else self.first_seed + i, g, w)
                for i, (g, w) in enumerate(zip(gt, wm))]


@dataclass(frozen=True)
class Summary:
    """The ``summary`` object. Metrics missing from the file are None; ``raw`` holds every field."""

    world_model: str | None
    env_id: str | None
    protocol: str | None
    protocol_version: str | None   # as stored, or inferred from ``protocol`` for older files
    metrics_version: str | None
    n_policies: int | None
    seeds: int | None
    first_seed: int | None
    horizon: int | None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def metric(self, name: str) -> float | None:
        """A numeric summary value by name, with dots for nesting: ``"spearman"``, ``"core.mmrv"``,
        ``"verdicts.false_pass_rate"``. None if the path is missing or the value is not a number."""
        node: Any = self.raw
        for part in name.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return None
            node = node[part]
        return _number(node)

    @property
    def spearman(self) -> float | None:
        return self.metric("spearman")

    @property
    def pearson(self) -> float | None:
        return self.metric("pearson")

    @property
    def kendall_tau_b(self) -> float | None:
        return self.metric("kendall_tau_b")

    @property
    def mmrv(self) -> float | None:
        return self.metric("mmrv")

    @property
    def mean_abs_gap(self) -> float | None:
        return self.metric("mean_abs_gap")

    @property
    def pairwise_agreement(self) -> float | None:
        return self.metric("pairwise_agreement")

    @property
    def core(self) -> Mapping[str, Any]:
        """The anchor-free ``core`` metrics (empty if the file predates them)."""
        c = self.raw.get("core")
        return c if isinstance(c, Mapping) else {}

    @property
    def success_coverage(self) -> float:
        """The success threshold for this file's episodes: the one stored with its verdicts, else the task's."""
        v = self.raw.get("verdicts")
        stored = _number(v.get("success_coverage")) if isinstance(v, Mapping) else None
        if stored is not None:
            return stored
        return TASK_SUCCESS_COVERAGE.get(self.env_id or "", SUCCESS_COVERAGE)

    @property
    def is_real(self) -> bool:
        """Whether the ground truth is logged real episodes instead of simulation (``modo_sim.bench.real_results``)."""
        return self.raw.get("ground_truth") == "real"


@dataclass(frozen=True)
class FidelityResult:
    """A loaded result file."""

    summary: Summary
    policies: tuple[PolicyRecord, ...]
    path: Path | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def policy_names(self) -> list[str]:
        return [p.name for p in self.policies]

    def policy(self, name: str) -> PolicyRecord:
        """The row of policy ``name`` (KeyError if absent)."""
        for p in self.policies:
            if p.name == name:
                return p
        raise KeyError(f"no policy {name!r} in {self.path or 'this result'}; policies: {', '.join(self.policy_names)}")

    def episodes(self) -> list[Episode]:
        """Every policy's per-start-state records, policy by policy."""
        return [e for p in self.policies for e in p.episodes()]

    def scores(self) -> dict[str, tuple[float, float]]:
        """``{policy: (physics mean, imagined mean)}``, the pairs the ranking metrics are computed from."""
        return {p.name: (p.gt_final_coverage, p.wm_final_coverage) for p in self.policies}


def _int(x: Any) -> int | None:
    return x if isinstance(x, int) and not isinstance(x, bool) else None


def _str(x: Any) -> str | None:
    return x if isinstance(x, str) else None


def _check_protocol(summary: Mapping[str, Any], protocols: Iterable[str] | None, where: str) -> str | None:
    proto, version = summary.get("protocol"), summary.get("protocol_version")
    if proto is not None and proto not in PROTOCOL_VERSION:
        raise ProtocolVersionError(f"{where}: protocol {proto!r} is not a push-task protocol this modo-sim knows "
                                   f"({', '.join(sorted(PROTOCOL_VERSION))}); a newer modo-sim may read it")
    if version is not None and version not in KNOWN_PROTOCOL_VERSIONS:
        raise ProtocolVersionError(f"{where}: protocol_version {version!r} is unknown to this modo-sim "
                                   f"(known: {', '.join(sorted(KNOWN_PROTOCOL_VERSIONS))}); upgrade modo-sim to "
                                   "read it")
    if proto is not None and version is not None and PROTOCOL_VERSION[proto] != version:
        raise ProtocolVersionError(f"{where}: protocol {proto!r} has version {PROTOCOL_VERSION[proto]!r}, but the "
                                   f"file records protocol_version {version!r}")
    if version is None and proto is not None:
        version = PROTOCOL_VERSION[proto]
    if protocols is not None:
        wanted = set(protocols)
        if version not in wanted:
            raise ProtocolVersionError(f"{where}: protocol_version {version!r} is not one of the requested "
                                       f"{sorted(wanted)}")
    return version


def _row(row: Any, i: int, first_seed: int | None, where: str) -> PolicyRecord:
    if not isinstance(row, Mapping):
        raise ResultFormatError(f"{where}: policies[{i}] is not an object")
    name = row.get("policy")
    if not isinstance(name, str) or not name:
        raise ResultFormatError(f"{where}: every policy row needs a non-empty policy name (row {i})")
    at = f"{where}: policy {name}"
    per = {}
    for side in ("gt", "wm"):
        key = f"{side}_final_coverage_per_seed"
        per[side] = _numbers(row.get(key), f"{at}: {key}")
        if per[side] is not None and not per[side]:
            raise ResultFormatError(f"{at}: {key} is empty")
    if (per["gt"] is None) != (per["wm"] is None) or (per["gt"] and per["wm"] and len(per["gt"]) != len(per["wm"])):
        raise ResultFormatError(f"{at}: physics and imagined per-start-state lists must both be present and "
                                "the same length")
    means = {}
    for side in ("gt", "wm"):
        stored = _number(row.get(f"{side}_final_coverage"))
        if stored is None and per[side] is None:
            raise ResultFormatError(f"{at}: needs {side}_final_coverage or {side}_final_coverage_per_seed")
        lst = per[side]
        means[side] = stored if stored is not None else _mean(lst) if lst is not None else math.nan
    return PolicyRecord(name=name, gt_final_coverage=means["gt"], wm_final_coverage=means["wm"],
                        gt_max_coverage=_number(row.get("gt_max_coverage")),
                        wm_max_coverage=_number(row.get("wm_max_coverage")),
                        gt_final_coverage_per_seed=per["gt"], wm_final_coverage_per_seed=per["wm"],
                        first_seed=first_seed, raw=row)


def parse_result(data: Any, *, protocols: Iterable[str] | None = None, path: Path | None = None) -> FidelityResult:
    """Check and wrap an already parsed result document (see :func:`load_result`)."""
    where = str(path) if path is not None else "result"
    if not isinstance(data, Mapping) or not isinstance(data.get("summary"), Mapping):
        raise ResultFormatError(f"{where}: expected an object with a summary object")
    rows = data.get("policies")
    if not isinstance(rows, list) or not rows:
        raise ResultFormatError(f"{where}: expected a non-empty policies list")
    s = data["summary"]
    version = _check_protocol(s, protocols, where)
    first_seed = _int(s.get("first_seed"))
    policies = tuple(_row(r, i, first_seed, where) for i, r in enumerate(rows))
    names = [p.name for p in policies]
    if len(set(names)) != len(names):
        raise ResultFormatError(f"{where}: policy names must be unique")
    summary = Summary(world_model=_str(s.get("world_model")), env_id=_str(s.get("env_id")),
                      protocol=_str(s.get("protocol")), protocol_version=version,
                      metrics_version=_str(s.get("metrics_version")), n_policies=_int(s.get("n_policies")),
                      seeds=_int(s.get("seeds")), first_seed=first_seed, horizon=_int(s.get("horizon")), raw=s)
    return FidelityResult(summary=summary, policies=policies, path=path, raw=data)


def load_result(path: str | Path, *, protocols: Iterable[str] | None = None) -> FidelityResult:
    """Read a Fidelity result JSON file.

    Raises :class:`ResultFormatError` (a ``ValueError``) if the file is not a push-task Fidelity result and
    :class:`ProtocolVersionError` if its protocol is unknown, inconsistent or, with ``protocols`` given, not one
    of those protocol versions (for example ``protocols=("1.0",)``).
    """
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ResultFormatError(f"{p}: not valid JSON ({e})") from e
    return parse_result(data, protocols=protocols, path=p)


def iter_results(paths: Iterable[str | Path], *, protocols: Iterable[str] | None = None,
                 skip_other: bool = True) -> Iterator[FidelityResult]:
    """Load many files (folders are searched for ``*.json``, recursively), in sorted order.

    With ``skip_other`` (default), files that are not Fidelity results or have another protocol version are skipped
    silently, which suits scanning ``research/results/``; otherwise the first such file raises.
    """
    wanted = None if protocols is None else tuple(protocols)
    files: list[Path] = []
    for item in paths:
        q = Path(item)
        files.extend(sorted(q.rglob("*.json")) if q.is_dir() else [q])
    for f in files:
        try:
            yield load_result(f, protocols=wanted)
        except ResultFormatError:
            if not skip_other:
                raise
