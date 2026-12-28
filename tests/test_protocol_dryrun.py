# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Real Push-T Protocol dry run with MuJoCo as the robot (issue #424): 2 policies x 3 start poses."""

from __future__ import annotations

import csv
import json

import pytest

from modo_sim.real import protocol as rp
from modo_sim.real import protocol_dryrun as dr


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("dry")
    return out, dr.dry_run(out, ["expert_eps0", "random"], 3, log=lambda *_: None)


def test_log_scores_and_matches_the_benchmark(run):
    out, res = run
    assert res["match"] and res["max_abs_coverage_difference"] <= dr.MATCH_TOLERANCE
    assert res["episodes"] == 6 and res["start_poses"] == 3 and res["policies"] == ["expert_eps0", "random"]
    proto = json.loads((out / "protocol.json").read_text())
    log = rp.read_episodes(out / "episodes.csv")
    assert rp.validate_episodes(proto, log) == []                 # the protocol's own checker accepts the log
    with open(out / "episodes.csv", newline="") as f:
        assert tuple(next(csv.reader(f))) == dr.COLUMNS           # the template's columns
    scored = json.loads((out / "scored.json").read_text())
    assert scored["summary"]["ground_truth"] == "real" and scored["summary"]["lab"] == "dry run (MuJoCo)"
    assert res["per_policy"]["expert_eps0"]["dry_run_mean_coverage"] > res["per_policy"]["random"][
        "dry_run_mean_coverage"]


def test_rerun_reuses_the_log_and_a_changed_log_is_caught(run, tmp_path):
    out, res = run
    stamp = (out / "episodes.csv").read_text()
    assert dr.dry_run(out, ["expert_eps0", "random"], 3, log=lambda *_: pytest.fail("reran an episode")) == res
    assert (out / "episodes.csv").read_text() == stamp
    # a log whose coverage disagrees with its own final pose fails the protocol's checks
    with open(out / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rows[0]["final_coverage"] = "0.5" if float(rows[0]["final_coverage"]) > 0.6 else "0.99"
    bad = tmp_path / "bad"
    bad.mkdir()
    with open(bad / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dr.COLUMNS))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="fails the protocol's checks"):
        dr.dry_run(bad, ["expert_eps0", "random"], 3, log=lambda *_: None)


def test_compare_flags_a_difference(run):
    out, _ = run
    scored = json.loads((out / "scored.json").read_text())
    bench = json.loads((out / "benchmark.json").read_text())
    bench["policies"][0]["gt_final_coverage_per_seed"][1] += 0.01
    cmp = dr.compare(scored, bench)
    assert not cmp["match"] and cmp["max_abs_coverage_difference"] == pytest.approx(0.01)


def test_choices_are_checked():
    proto = {"policies": [{"policy": "a", "spec": ["dp", "policies/a.pt"]}], "start_poses": [{"seed": 1}] * 4}
    assert len(dr.cut_protocol(proto, None, 2)["start_poses"]) == 2
    with pytest.raises(ValueError, match="not in the protocol"):
        dr.cut_protocol(proto, ["b"])
    with pytest.raises(ValueError, match="--kit-dir"):
        dr._spec(proto["policies"][0], None)
