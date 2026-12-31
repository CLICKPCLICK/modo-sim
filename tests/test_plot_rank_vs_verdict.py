# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import plot_rank_vs_verdict as prv  # noqa: E402

RUN88B = ROOT / "research/results/push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json"


def test_summary_matches_result_file():
    doc = json.loads(RUN88B.read_text())
    s = prv.summarise(doc)
    assert round(s["spearman_all"], 6) == round(doc["summary"]["spearman"], 6)
    assert round(s["kappa_all"], 6) == round(doc["summary"]["verdicts"]["kappa"], 6)
    assert s["n_states"] == 80 and s["n_nontrivial"] == 8
    assert s["order"][0] == "expert_eps0"


def test_labels():
    assert prv.label("expert_eps0.25") == "scripted planner, noise 0.25"
    assert prv.label("dp_pusht_state_step90000") == "Diffusion Policy, 90k steps"
    assert prv.label("hold") == "hold"
