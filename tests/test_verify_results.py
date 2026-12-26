# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval verify: recompute a result file's summary from its per-start-state data (issue #122)."""
import copy
import json
from pathlib import Path

import pytest

from modo_sim.bench.verify import main, verify, verify_file
from modo_sim.cli import main as cli_main

RESULTS = Path(__file__).resolve().parents[1] / "research" / "results"
P10 = sorted(f for f in RESULTS.rglob("fidelity_*.json") if ".partial." not in f.name
             and json.loads(f.read_text(encoding="utf-8")).get("summary", {}).get("protocol_version") == "1.0")


def test_there_are_protocol_1_files():
    assert len(P10) >= 10


@pytest.mark.parametrize("path", P10, ids=lambda p: p.name)
def test_every_committed_protocol_1_file_verifies(path):
    assert verify_file(path) == []


SAMPLE = next(f for f in P10 if f.name.startswith("fidelity_oracle_mixed"))


def _sample():
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


def test_one_edited_per_seed_number_is_caught():
    d = _sample()
    d["policies"][0]["wm_final_coverage_per_seed"][3] = min(1.0, d["policies"][0]["wm_final_coverage_per_seed"][3] + 0.25)
    errs = verify(d)
    assert any("mean of wm_final_coverage_per_seed" in e for e in errs)


def test_edited_summary_metric_and_verdict_are_caught():
    d = _sample()
    d["summary"]["spearman"] = d["summary"]["spearman"] - 0.01
    d["summary"]["verdicts"]["kappa"] = 0.99
    errs = verify(d)
    assert any(e.startswith("summary.spearman") for e in errs)
    assert any(e.startswith("summary.verdicts.kappa") for e in errs)


def test_schema_and_protocol_problems():
    d = _sample()
    bad = copy.deepcopy(d)
    bad["summary"]["protocol_version"] = "0.2"
    assert any("protocol_version" in e for e in verify(bad))
    bad = copy.deepcopy(d)
    bad["summary"]["n_policies"] += 1
    assert any("n_policies" in e for e in verify(bad))
    bad = copy.deepcopy(d)
    bad["policies"][1]["policy"] = bad["policies"][0]["policy"]
    assert "policy names missing or repeated" in verify(bad)
    bad = copy.deepcopy(d)
    bad["policies"][0]["gt_final_coverage_per_seed"] = bad["policies"][0]["gt_final_coverage_per_seed"][:-1]
    assert any("start states" in e for e in verify(bad))
    assert verify({"summary": {}}) and verify([])


def test_command_line_exit_codes(tmp_path, capsys):
    good = SAMPLE
    d = _sample()
    d["policies"][-1]["gt_final_coverage"] = 0.123
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(d))
    assert main([str(good)]) == 0
    assert cli_main(["verify", str(good)]) == 0
    assert cli_main(["verify", str(good), str(edited)]) == 1
    out = capsys.readouterr().out
    assert f"FAIL {edited}" in out and "gt_final_coverage is 0.123" in out
    assert main([str(tmp_path / "missing.json")]) == 1


def test_help_mentions_verify(capsys):
    with pytest.raises(SystemExit):
        cli_main(["--help"])
    assert "modo-eval verify RESULT.json" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "per-start-state" in capsys.readouterr().out


# --- every committed result file (review on #191) ---------------------------------------------------------

from modo_sim.bench.verify import OLD_METRICS_NOTE, check, check_file  # noqa: E402

ALL = sorted(RESULTS.rglob("*.json"))


@pytest.mark.parametrize("path", ALL, ids=lambda p: p.relative_to(RESULTS).as_posix())
def test_no_committed_result_file_fails(path):
    status, msgs = check_file(path)
    assert status in ("OK", "SKIP"), msgs


def test_other_schemas_are_skipped_not_failed(capsys):
    pp = next(RESULTS.glob("pick_place/fidelity_pp_*_v1_*.json"))
    gpu = RESULTS / "push_t" / "kaggle_run1_gpu.json"
    for f in (pp, gpu):
        status, msgs = check_file(f)
        assert status == "SKIP" and "not a push-task Fidelity result" in msgs[0]
    assert main([str(pp), str(gpu)]) == 0
    assert capsys.readouterr().out.startswith("SKIP ")


def test_rounded_summary_values_are_accepted():
    d = _sample()
    d["summary"]["spearman"] = round(d["summary"]["spearman"], 4)
    d["summary"]["mmrv"] = round(d["summary"]["mmrv"], 3)
    assert verify(d) == []
    d["summary"]["spearman"] = round(d["summary"]["spearman"], 4) + 0.001   # wrong at the 4th decimal
    assert any(e.startswith("summary.spearman") for e in verify(d))


def test_files_before_metrics_v081_get_a_note_not_a_failure():
    d = _sample()
    del d["summary"]["metrics_version"]
    d["summary"]["spearman"] = 0.5                                            # an older definition's value
    status, msgs = check(d)
    assert status == "OK" and msgs and msgs[0].startswith(OLD_METRICS_NOTE)
    d["policies"][0]["gt_final_coverage"] = 0.123                             # structure is still checked
    assert check(d)[0] == "FAIL"


def test_verify_runs_without_torch():
    """modo-eval verify must work on a plain install (no PyTorch): checking stored results needs no model."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    f = root / "research/results/push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json"
    code = ("import sys; sys.modules['torch'] = None\n"
            "from modo_sim.bench.verify import verify_file\n"
            f"errs = verify_file({str(f)!r}); print('errors', errs); sys.exit(1 if errs else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout + r.stderr
