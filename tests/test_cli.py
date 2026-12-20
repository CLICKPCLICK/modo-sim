# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval: track presets, the plain-language verdict and the pre-filled submit link."""

from urllib.parse import parse_qs, urlparse

import pytest

from modo_sim import cli


def _result(pairs):
    rows = [{"policy": n, "gt_final_coverage": g, "wm_final_coverage": w} for n, g, w in pairs]
    return {"summary": {"world_model": "my_wm", "spearman": 0.5, "mmrv": 0.1, "mean_abs_gap": 0.2,
                        "n_policies": len(rows), "seeds": 5}, "policies": rows}


def test_tracks_match_the_leaderboard():
    assert cli.TRACKS["mixed"]["seeds"] == 30 and cli.TRACKS["mixed"]["expert_eps"] == (0.0, 0.25, 0.5)
    assert cli.TRACKS["gpu"]["steps"] == tuple(range(10000, 100001, 10000)) and cli.TRACKS["gpu"]["seeds"] == 50
    assert cli.kit_files("quick", False)[-1] == "config.json"
    assert "world_model/wm.pt" in cli.kit_files("quick", True)


def test_verdict_names_swapped_pairs_and_the_worst_error():
    lines = cli.verdict(_result([("good", 0.9, 0.5), ("bad", 0.3, 0.6), ("hold", 0.1, 0.1)]))
    assert any("good  vs  bad" in line for line in lines)
    assert any("Largest scoring error: good, under-rated by 0.40" in line for line in lines)


def test_verdict_when_the_order_is_right():
    lines = cli.verdict(_result([("a", 0.9, 0.8), ("b", 0.3, 0.2)]))
    assert any("Same order as physics" in line for line in lines)


def test_submit_link_is_prefilled():
    q = parse_qs(urlparse(cli.submit_link(_result([("a", 0.9, 0.8)]))).query)
    assert q["model_name"] == ["my_wm"] and q["spearman"] == ["0.500"] and q["mmrv"] == ["0.100"]


def test_help_lists_tracks(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "mixed" in capsys.readouterr().out


def test_run_benchmark_function_returns_summary_and_rows(tmp_path):
    from modo_sim.bench.fidelity import run_benchmark

    res = run_benchmark("oracle", seeds=2, horizon=20, bootstrap=0, gt_cache=tmp_path)
    assert {r["policy"] for r in res["policies"]} == {"random", "hold"}
    assert res["summary"]["n_policies"] == 2 and "spearman" in res["summary"]
