# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Cross-platform result comparison (issue #145)."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cps", ROOT / "scripts" / "compare_platform_summaries.py")
cps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cps)

SAMPLE = ROOT / "research" / "results" / "push_t" / "fidelity_oracle_mixed_80seeds_p10_test_kaggle_run89b.json"


def _copies(tmp_path, edit=None):
    d = json.loads(SAMPLE.read_text(encoding="utf-8"))
    files = []
    for i, lab in enumerate(("linux", "macos", "windows")):
        c = copy.deepcopy(d)
        if edit and i == 2:
            edit(c)
        f = tmp_path / f"{lab}.json"
        f.write_text(json.dumps(c))
        files.append(str(f))
    return files


def test_three_copies_of_one_summary_agree(tmp_path, capsys):
    assert cps.main(_copies(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "AGREE" in out and "spearman" in out and "false_pass" in out


def test_small_differences_within_tolerance_pass(tmp_path):
    def nudge(d):
        for r in d["policies"]:
            r["gt_final_coverage"] += 0.004
    assert cps.main(_copies(tmp_path, nudge)) == 0


def test_a_flipped_policy_pair_fails(tmp_path, capsys):
    def swap(d):
        rows = sorted(d["policies"], key=lambda r: r["gt_final_coverage"])
        lo, hi = rows[0], rows[-1]
        lo["gt_final_coverage"], hi["gt_final_coverage"] = hi["gt_final_coverage"], lo["gt_final_coverage"]
    assert cps.main(_copies(tmp_path, swap)) == 1
    assert "gt order of" in capsys.readouterr().out


def test_metric_difference_fails(tmp_path, capsys):
    def drift(d):
        d["summary"]["mmrv"] += 0.2
    assert cps.main(_copies(tmp_path, drift) + ["--labels", "L", "M", "W"]) == 1
    assert "W: mmrv" in capsys.readouterr().out


def test_different_policies_or_start_states_fail(tmp_path):
    assert cps.main(_copies(tmp_path, lambda d: d["policies"].pop())) == 1
    assert cps.main(_copies(tmp_path, lambda d: d["summary"].update(seeds=3))) == 1


def test_order_flips_ignores_near_ties():
    assert cps.order_flips({"a": 0.50, "b": 0.49}, {"a": 0.49, "b": 0.50}, 0.02) == []
    assert cps.order_flips({"a": 0.60, "b": 0.40}, {"a": 0.40, "b": 0.60}, 0.02) == [("a", "b")]


def test_physics_only_run_and_comparison(tmp_path, capsys):
    out = tmp_path / "phys.json"
    assert cps.main(["--run", str(out), "--seeds", "1", "--horizon", "5"]) == 0
    d = json.loads(out.read_text())
    assert d["summary"]["kind"] == "physics_only" and d["summary"]["first_seed"] == 200000
    assert [r["policy"] for r in d["policies"]] == ["expert_eps0", "expert_eps0.25", "expert_eps0.5", "random", "hold"]
    assert all(len(r["gt_final_coverage_per_seed"]) == 1 and "wm_final_coverage" not in r for r in d["policies"])
    assert cps.main([str(out), str(out), str(out)]) == 0
    assert "gt_passes" in capsys.readouterr().out


def test_kit_policies_that_do_not_load_are_left_out(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cps, "kit_policies", lambda: [("dp", str(tmp_path / "missing.pt"))])
    d = cps.physics_summary(seeds=1, horizon=3, kit=True)
    assert [r["policy"] for r in d["policies"]][0] == "expert_eps0"
    assert "skipped" in capsys.readouterr().err


def test_workflow_is_manual_only_and_uses_the_kit():
    text = (ROOT / ".github" / "workflows" / "platform-agreement.yml").read_text()
    yaml = pytest.importorskip("yaml")
    triggers = yaml.safe_load(text)[True]          # YAML reads the key "on" as True
    assert list(triggers) == ["workflow_dispatch"]
    assert "--kit" in text and "libegl" not in text
