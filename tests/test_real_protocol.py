# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The Real Push-T Protocol (issue #412): protocol file, validator and scorer on a synthetic lab log."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from modo_sim.bench import real_results as rr
from modo_sim.real import protocol as rp

PROTOCOL_FILE = Path(__file__).resolve().parents[1] / "protocol" / "real_pusht" / "protocol.json"


@pytest.fixture(scope="module")
def proto():
    return rp.load_protocol(PROTOCOL_FILE)


def _log(proto, skill=None):
    """A complete lab log: better policies end nearer the goal. Coverage is computed from the final pose."""
    rng = np.random.default_rng(0)
    skill = skill or {p["policy"]: 1 - i / 10 for i, p in enumerate(proto["policies"])}
    out = []
    for p in proto["policies"]:
        for s in proto["start_poses"]:
            w = skill[p["policy"]] * rng.uniform(0.7, 1.0)
            x, y, yaw = (1 - w) * s["t_x"], (1 - w) * s["t_y"], (1 - w) * s["t_yaw"]
            cov = rp._coverage(x, y, yaw)
            rec = {"policy": p["policy"], "start_pose_id": s["start_pose_id"], "seed": s["seed"],
                   "steps": proto["control"]["episode_steps"], "final_t_x": x, "final_t_y": y, "final_t_yaw": yaw,
                   "final_coverage": round(cov, 4), "success": cov >= 0.95,
                   "video": f"videos/{p['policy']}_{s['start_pose_id']}.mp4", "tracker": "aruco-v2",
                   "date": "2027-01-10", "operator": "lab A"}
            if "checkpoint" in p:
                rec["checkpoint_sha256"] = p["checkpoint"]["sha256"]
            out.append(rec)
    return out


def test_committed_protocol_matches_the_code(proto):
    # the protocol changes only on purpose: regenerate it with `python -m modo_sim.real.protocol make` and bump
    # its version if this fails (the modo_sim version it was made with is recorded, not compared)
    made = rp.build_protocol()
    assert {k: v for k, v in proto.items() if k != "modo_sim_version"} == {k: v for k, v in made.items() if k != "modo_sim_version"}
    assert proto["version"] == "1.0" and proto["control"] == {**proto["control"], "rate_hz": 50.0, "episode_steps": 150}
    assert [s["seed"] for s in proto["start_poses"]] == list(range(200000, 200020))
    names = [p["policy"] for p in proto["policies"]]
    assert names == ["dp_pusht_state_step10000", "dp_pusht_state_step30000", "dp_pusht_state_step50000",
                     "dp_pusht_state_step70000", "dp_pusht_state_step90000", "expert_eps0", "expert_eps0.25",
                     "expert_eps0.5", "random", "hold"]
    for p in proto["policies"][:5]:
        assert len(p["checkpoint"]["sha256"]) == 64 and p["checkpoint"]["revision"] == rp.KIT_REVISION


def test_start_poses_are_the_benchmark_start_states(proto):
    import gymnasium as gym

    import modo_sim.env  # noqa: F401
    env = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    env.reset(seed=200003)
    st = env._build_state_vector()
    s = proto["start_poses"][3]
    assert np.allclose([s["pusher_x"], s["pusher_y"], s["t_x"], s["t_y"]], st[[0, 1, 4, 5]], atol=1e-5)
    assert np.isclose(s["t_yaw"], np.arctan2(st[7], st[6]), atol=1e-5)
    env.close()


def test_valid_log_passes_and_scores_outcomes(proto):
    log = _log(proto)
    assert rp.validate_episodes(proto, log) == []
    doc = rp.score(proto, log, lab="lab A")
    s = doc["summary"]
    assert s["kind"] == "real_protocol_outcomes" and s["seeds"] == 20 and s["lab"] == "lab A"
    assert s["real_protocol_sha256"] == rp.protocol_sha256(proto)
    rows = {r["policy"]: r for r in doc["policies"]}
    assert rows["dp_pusht_state_step10000"]["gt_final_coverage"] > rows["hold"]["gt_final_coverage"]
    assert rows["dp_pusht_state_step10000"]["episodes"][0]["video"].endswith("s200000.mp4")


def test_scored_with_a_fidelity_result_is_a_valid_real_result(proto):
    log = _log(proto)
    rng = np.random.default_rng(3)
    fid = {"summary": {"world_model": "wm_test", "env_id": "ModoPushT-v0", "horizon": 150, "first_seed": 200000,
                       "seeds": 30},
           "policies": [{"policy": p["policy"], "wm_final_coverage_per_seed": rng.uniform(0, 1, 30).tolist()}
                        for p in proto["policies"]]}
    doc = rp.score(proto, log, fid)
    assert rr.validate(doc) == [] and rr.is_real(doc)
    assert doc["summary"]["world_model"] == "wm_test" and "spearman" in doc["summary"]
    row = doc["policies"][0]
    assert row["wm_final_coverage_per_seed"] == fid["policies"][0]["wm_final_coverage_per_seed"][:20]
    assert row["gt_final_coverage_per_seed"] == [e["final_coverage"] for e in log[:20]]
    simple = {"world_model": "wm_b", "scores": {p["policy"]: [0.5] * 20 for p in proto["policies"]}}
    assert rp.score(proto, log, simple)["summary"]["world_model"] == "wm_b"
    with pytest.raises(ValueError, match="covers seeds"):
        rp.score(proto, log, {**fid, "summary": {**fid["summary"], "first_seed": 200005}})
    with pytest.raises(ValueError, match="horizon"):
        rp.score(proto, log, {**fid, "summary": {**fid["summary"], "horizon": 300}})


@pytest.mark.parametrize("break_it,message", [
    (lambda log: log.pop(7), "no record for 1 start pose"),
    (lambda log: log.append(dict(log[0])), "2 records, expected one"),
    (lambda log: log[3].update(seed=123), "seed 123"),
    (lambda log: log[3].update(policy="my_policy"), "not in the protocol"),
    (lambda log: log[3].update(start_pose_id="s999"), "start pose 's999' is not in the protocol"),
    (lambda log: log[0].update(checkpoint_sha256="0" * 64), "checkpoint SHA-256"),
    (lambda log: log[0].pop("checkpoint_sha256"), "checkpoint_sha256 is required"),
    (lambda log: log[2].update(final_coverage=min(1.0, log[2]["final_coverage"] + 0.3) if log[2]["final_coverage"] < 0.7
                               else 0.1), "covers"),
    (lambda log: log[2].update(success=not log[2]["success"]), "does not follow the rule"),
    (lambda log: log[2].update(steps=300), "300 steps"),
    (lambda log: log[2].pop("video"), "missing video"),
    (lambda log: log[2].update(final_coverage=1.5), "not a number in [0, 1]"),
])
def test_validator_rejects(proto, break_it, message):
    log = _log(proto)
    break_it(log)
    problems = rp.validate_episodes(proto, log)
    assert any(message in m for m in problems), problems
    with pytest.raises(ValueError, match="problem"):
        rp.score(proto, log)


def test_csv_log_and_command_line(proto, tmp_path, capsys):
    log = _log(proto)
    path = tmp_path / "lab.csv"
    keys = sorted({k for r in log for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log)
    back = rp.read_episodes(path)
    assert back[0]["seed"] == 200000 and isinstance(back[0]["success"], bool)
    assert rp.validate_episodes(proto, back) == []
    assert rp.main(["check", "--protocol", str(PROTOCOL_FILE), "--episodes", str(path)]) == 0
    out = tmp_path / "outcomes.json"
    assert rp.main(["score", "--protocol", str(PROTOCOL_FILE), "--episodes", str(path), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["summary"]["kind"] == "real_protocol_outcomes"
    js = tmp_path / "lab.json"
    js.write_text(json.dumps({"episodes": log[1:]}))
    assert rp.main(["check", "--protocol", str(PROTOCOL_FILE), "--episodes", str(js)]) == 1
    assert "1 problem(s)" in capsys.readouterr().out


def test_protocol_file_kind_is_checked(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"protocol": "other"}))
    with pytest.raises(ValueError, match="not a modo-real-pusht"):
        rp.load_protocol(p)


# ------------------------------------------------------------------ issue #566: compare a log with a baseline log
def test_compare_identical_logs_has_no_findings(proto):
    log = _log(proto)
    cmp = rp.compare_logs(log, [dict(r) for r in log])
    assert rp.format_comparison(cmp) == []
    assert cmp["matched"] == len(proto["policies"]) * len(proto["start_poses"])


def test_compare_reports_exactly_the_planted_changes(proto):
    base = _log(proto)
    cur = [dict(r) for r in base]
    removed = [cur.pop(3), cur.pop(40)]                 # two episodes gone
    cur.append(dict(cur[10]))                           # one episode repeated
    flip = 20                                           # one episode's outcome flipped
    was = bool(cur[flip]["success"])
    cur[flip] = {**cur[flip], "success": not was, "final_coverage": 0.5}
    cmp = rp.compare_logs(base, cur)
    assert [(m["policy"], m["start_pose_id"]) for m in cmp["missing"]] == sorted(
        (r["policy"], r["start_pose_id"]) for r in removed)
    assert cmp["unexpected"] == []
    assert [(d["log"], d["policy"], d["start_pose_id"], d["count"]) for d in cmp["duplicates"]] == [
        ("episodes", cur[10]["policy"], cur[10]["start_pose_id"], 2)]
    assert len(cmp["flips"]) == 1
    f = cmp["flips"][0]
    assert (f["policy"], f["start_pose_id"], f["change"]) == (cur[flip]["policy"], cur[flip]["start_pose_id"],
                                                     "success_to_failure" if was else "failure_to_success")
    assert f["coverage"] == 0.5 and f["coverage_change"] == round(0.5 - f["baseline_coverage"], 4)
    assert len(rp.format_comparison(cmp)) == 4


def test_compare_matches_by_pose_not_row_order(proto):
    base = _log(proto)
    cur = list(reversed([dict(r) for r in base]))
    assert rp.format_comparison(rp.compare_logs(base, cur)) == []


def test_check_cli_baseline_is_advisory(proto, tmp_path, capsys):
    base = _log(proto)
    cur = [dict(r) for r in base]
    cur[0] = {**cur[0], "success": not cur[0]["success"]}
    expected = "success to failure" if not base[0]["success"] else "failure to success"
    paths = []
    for name, recs in (("base.json", base), ("cur.json", cur)):
        p = tmp_path / name
        p.write_text(json.dumps(recs))
        paths.append(p)
    # the baseline has a success that breaks the 0.95 rule, so it fails the protocol check: no comparison, and the
    # checked log's exit code is unchanged
    code = rp.main(["check", "--protocol", str(PROTOCOL_FILE), "--episodes", str(paths[0]), "--baseline", str(paths[1])])
    out = capsys.readouterr().out
    assert code == 0
    assert "baseline:" in out and "comparison skipped" in out and expected not in out


def test_check_cli_baseline_compares_two_valid_logs(proto, tmp_path, capsys):
    base = _log(proto)
    cur = [dict(r) for r in base]
    # a second valid log: one episode ends at the goal (a success that follows the 0.95 rule)
    cur[0] = {**cur[0], "final_t_x": 0.0, "final_t_y": 0.0, "final_t_yaw": 0.0, "final_coverage": 1.0, "success": True}
    paths = []
    for name, recs in (("base.json", base), ("cur.json", cur)):
        p = tmp_path / name
        p.write_text(json.dumps(recs))
        paths.append(p)
    code = rp.main(["check", "--protocol", str(PROTOCOL_FILE), "--episodes", str(paths[1]), "--baseline", str(paths[0])])
    out = capsys.readouterr().out
    assert code == 0 and "0 problem(s)" in out
    assert ("failure to success" in out) == (not base[0]["success"]) and "comparison skipped" not in out
