# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Tests for ``modo-eval reproduce`` (issue #261): rerun a stored result's command and compare."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from modo_sim.bench import reproduce as rp
from modo_sim.cli import main as cli_main


@pytest.fixture(scope="module")
def small_result(tmp_path_factory) -> Path:
    """A small stored result: the frozen world, the clean planner plus references, 2 start states, 20 steps."""
    d = tmp_path_factory.mktemp("stored")
    out = d / "small.json"
    proc = subprocess.run([sys.executable, "-m", "modo_sim.bench.fidelity", "--world-model", "frozen", "--expert-eps",
                           "0", "--seeds", "2", "--horizon", "20", "--bootstrap", "0", "--out", str(out)],
                          capture_output=True, text=True, cwd=d)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return out


def test_identical_rerun(small_result, capsys):
    assert cli_main(["reproduce", str(small_result)]) == 0
    text = capsys.readouterr().out
    assert "IDENTICAL: all 3 policies match on 2 start states" in text
    assert '"spearman"' not in text  # the rerun's summary dump is not echoed


def test_subset_of_start_states(small_result, tmp_path, capsys):
    out = tmp_path / "rerun.json"
    assert rp.main([str(small_result), "--seeds", "1", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["summary"]["seeds"] == 1
    assert "match on 1 start states" in capsys.readouterr().out


def test_changed_value_and_versions_are_reported(small_result, tmp_path, capsys):
    d = json.loads(small_result.read_text())
    d["policies"][0]["gt_final_coverage_per_seed"][1] += 0.1
    d["summary"]["mujoco_version"] = "0.0.1"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(d))
    assert rp.main([str(bad)]) == 1
    text = capsys.readouterr().out
    assert "MuJoCo: the result used 0.0.1" in text
    assert "physics start state 200001" in text
    assert "DIFFERENT: 1 of 3 policies differ" in text


def test_dry_run_runs_nothing(small_result, capsys):
    assert rp.main([str(small_result), "--dry-run", "--seeds", "1"]) == 0
    text = capsys.readouterr().out
    assert "-m modo_sim.bench.fidelity" in text and "--seeds 1" in text and "Per-policy" not in text


def test_not_a_push_result(tmp_path, capsys):
    f = tmp_path / "x.json"
    f.write_text(json.dumps({"summary": {}, "rows": []}))
    assert rp.main([str(f)]) == 2
    assert "not a push-task Fidelity result" in capsys.readouterr().out


def test_bad_seeds_value(small_result):
    assert rp.main([str(small_result), "--seeds", "5"]) == 2


def test_program_detection():
    assert rp.program("/usr/bin/modo-eval --world-model oracle --seeds 3")[0] == "modo-eval"
    assert rp.program("benchmarks/fidelity.py --world-model frozen")[0] == "fidelity"
    assert rp.program("/x/modo_sim/cli.py --world-model kit")[0] == "modo-eval"
    for cmd in ("python/pick_place_fidelity.py --x 1", "", "/usr/bin/modo-eval verify a.json"):
        with pytest.raises(ValueError):
            rp.program(cmd)


def test_rebuild_replaces_run_options(tmp_path):
    s = {"seeds": 30, "command": "/bin/modo-eval --world-model oracle --track mixed --seeds 30 --out r.json "
                                 "--gt-cache=.c --workers 4 --skip-check"}
    args = rp.rebuild(s, tmp_path / "o.json", tmp_path / "c", seeds=3, workers=1)
    assert args[:2] == ["-m", "modo_sim.cli"]
    assert args.count("--seeds") == 1 and args[args.index("--seeds") + 1] == "3"
    assert args[args.index("--out") + 1] == str(tmp_path / "o.json")
    assert args[args.index("--gt-cache") + 1] == str(tmp_path / "c")
    assert "--track" in args and args[args.index("--track") + 1] == "mixed"
    assert args.count("--skip-check") == 1


def test_locked_test_split_needs_a_reason(tmp_path):
    s = {"seeds": 30, "first_seed": 900000,
         "command": "benchmarks/fidelity.py --world-model frozen --split test --log-test-use paper --out r.json"}
    with pytest.raises(PermissionError):
        rp.rebuild(s, tmp_path / "o.json", tmp_path / "c", None, 1)
    args = rp.rebuild(s, tmp_path / "o.json", tmp_path / "c", None, 1, log_test_use="rerun for review")
    assert args.count("--log-test-use") == 1 and args[args.index("--log-test-use") + 1] == "rerun for review"
    s2 = {"seeds": 2, "command": "benchmarks/fidelity.py --world-model frozen --first-seed 900000"}
    assert rp.uses_test_split("fidelity", rp.program(s2["command"])[1], s2)


def test_missing_policy_file_and_hf_cache_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        rp.localise(str(tmp_path / "nope.pt"))
    m = rp.HF_CACHE_PATH.search("/home/runner/.cache/huggingface/hub/models--clickpclick--modo-fidelity-kit/"
                                "snapshots/593a6f227238d1b248e24752bc8a7f7ed09f4f7a/policies/dp_pusht_state_step10000.pt")
    assert m is not None and m.groups() == ("clickpclick", "modo-fidelity-kit",
                                            "593a6f227238d1b248e24752bc8a7f7ed09f4f7a",
                                            "policies/dp_pusht_state_step10000.pt")


def test_compare_counts_missing_and_extra_policies():
    stored = {"summary": {}, "policies": [{"policy": "a", "gt_final_coverage_per_seed": [0.1, 0.2],
                                           "wm_final_coverage_per_seed": [0.1, 0.2]}]}
    fresh = {"policies": [{"policy": "b", "gt_final_coverage_per_seed": [0.1], "wm_final_coverage_per_seed": [0.1]}]}
    lines, bad = rp.compare(stored, fresh, 2)
    assert bad == 2 and any("missing from the rerun" in x for x in lines)


def test_environment_differences_empty_for_this_machine():
    import mujoco

    assert rp.environment_differences({"mujoco_version": mujoco.__version__}) == []
    assert rp.environment_differences({"torch_version": "0.0.0"})[0].startswith("PyTorch")


def test_windows_paths_in_the_command():
    prog, args = rp.program(r"C:\Users\me\modo-sim\benchmarks\fidelity.py --world-model frozen --seeds 2")
    assert prog == "fidelity" and args[:2] == ["--world-model", "frozen"]
