# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""``modo_sim.results`` (issue #482): typed access to Fidelity result files, checked on the committed files."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from modo_sim.bench.verify import skip_reason
from modo_sim.results import (
    FidelityResult,
    ProtocolVersionError,
    ResultFormatError,
    iter_results,
    load_result,
    parse_result,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"
RUN88B = RESULTS / "push_t" / "fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_committed_protocol_1_0_file():
    raw = _json(RUN88B)
    r = load_result(RUN88B)
    s = r.summary
    assert s.protocol == "1.0" and s.protocol_version == "1.0" and s.env_id == "ModoPushT-v0"
    assert s.spearman == raw["summary"]["spearman"] and s.mmrv == raw["summary"]["mmrv"]
    assert s.metric("core.mmrv") == raw["summary"]["core"]["mmrv"]
    assert s.metric("core.nope") is None and s.metric("world_model") is None   # missing, or not a number
    assert s.n_policies == len(r.policies) and s.seeds == raw["summary"]["seeds"]
    assert s.success_coverage == 0.95
    assert r.policy_names == [row["policy"] for row in raw["policies"]]

    p = r.policies[0]
    row = raw["policies"][0]
    assert p.gt_final_coverage == row["gt_final_coverage"] and p.wm_final_coverage == row["wm_final_coverage"]
    assert p.gap == pytest.approx(row["wm_final_coverage"] - row["gt_final_coverage"])
    assert p.n_episodes == s.seeds and p.raw["replay_t_err_cm@10/50/100"] == row["replay_t_err_cm@10/50/100"]
    eps = p.episodes()
    assert [e.start_state for e in eps] == list(range(s.first_seed, s.first_seed + s.seeds))
    assert eps[3].gt_final_coverage == row["gt_final_coverage_per_seed"][3]
    assert math.fsum(e.gt_final_coverage for e in eps) / len(eps) == pytest.approx(p.gt_final_coverage)
    assert eps[0].gt_passed(0.0) and not eps[0].wm_passed(1.01)
    assert len(r.episodes()) == s.seeds * len(r.policies)
    assert r.scores()[p.name] == (p.gt_final_coverage, p.wm_final_coverage)
    with pytest.raises(KeyError, match="no policy"):
        r.policy("not-a-policy")


def test_loader_agrees_with_verify_on_every_committed_file():
    """The loader accepts exactly the files ``modo-eval verify`` treats as Fidelity results."""
    accepted = rejected = 0
    for f in sorted(RESULTS.rglob("*.json")):
        try:
            data = _json(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        try:
            r = parse_result(data, path=f)
        except ResultFormatError:
            assert skip_reason(data) is not None, f
            rejected += 1
            continue
        assert skip_reason(data) is None, f
        assert isinstance(r, FidelityResult) and r.policies
        accepted += 1
    assert accepted >= 100 and rejected >= 50


def test_older_files_get_the_version_of_their_protocol():
    olds = [r for r in iter_results([RESULTS / "push_t"]) if r.summary.protocol == "matched"]
    assert olds and all(r.summary.protocol_version == "0.1-legacy" for r in olds)
    assert all(r.summary.raw.get("protocol_version") is None for r in olds)


def test_protocol_filter():
    assert load_result(RUN88B, protocols=("1.0",)).summary.protocol_version == "1.0"
    with pytest.raises(ProtocolVersionError, match="not one of the requested"):
        load_result(RUN88B, protocols=("0.1-legacy",))
    only_1_0 = list(iter_results([RESULTS / "push_t"], protocols=["1.0"]))
    assert only_1_0 and all(r.summary.protocol_version == "1.0" for r in only_1_0)


def _doc():
    return copy.deepcopy(_json(RUN88B))


@pytest.mark.parametrize("change,message", [
    (lambda d: d["summary"].update(protocol_version="9.0"), "unknown to this modo-sim"),
    (lambda d: d["summary"].update(protocol="teleport"), "not a push-task protocol"),
    (lambda d: d["summary"].update(protocol="matched"), "has version"),
])
def test_protocol_errors(change, message):
    d = _doc()
    change(d)
    with pytest.raises(ProtocolVersionError, match=message):
        parse_result(d)


@pytest.mark.parametrize("change,message", [
    (lambda d: d.pop("summary"), "summary object"),
    (lambda d: d.update(policies=[]), "non-empty policies list"),
    (lambda d: d["policies"].append(copy.deepcopy(d["policies"][0])), "policy names must be unique"),
    (lambda d: d["policies"][0].update(policy=""), "non-empty policy name"),
    (lambda d: d["policies"][0]["wm_final_coverage_per_seed"].pop(), "same length"),
    (lambda d: d["policies"][0].update(gt_final_coverage_per_seed=["x"]), "list of numbers"),
    (lambda d: [d["policies"][0].pop(k) for k in ("gt_final_coverage", "gt_final_coverage_per_seed",
                                                                 "wm_final_coverage_per_seed")],
     "needs gt_final_coverage"),
])
def test_format_errors(change, message):
    d = _doc()
    change(d)
    with pytest.raises(ResultFormatError, match=message):
        parse_result(d)


def test_means_from_per_seed_lists_and_task_threshold(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"summary": {"env_id": "ModoInsert-v0"},
                             "policies": [{"policy": "a", "gt_final_coverage_per_seed": [0.2, 0.4],
                                           "wm_final_coverage_per_seed": [0.6, 0.8]}]}))
    r = load_result(f)
    p = r.policy("a")
    assert p.gt_final_coverage == pytest.approx(0.3) and p.wm_final_coverage == pytest.approx(0.7)
    assert p.episodes()[1].start_state is None and r.summary.protocol_version is None
    assert r.summary.success_coverage == 0.64   # TASK_SUCCESS_COVERAGE for the insertion task
    assert r.summary.spearman is None and r.summary.core == {}


def test_invalid_json_and_strict_iteration(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ResultFormatError, match="not valid JSON"):
        load_result(bad)
    assert list(iter_results([tmp_path])) == []
    with pytest.raises(ResultFormatError):
        list(iter_results([tmp_path], skip_other=False))


def test_frozen():
    r = load_result(RUN88B)
    with pytest.raises(AttributeError):
        r.summary.world_model = "x"   # type: ignore[misc]
