# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Verdict abstention across world-model seeds (issue #117)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import verdict_abstention as va  # noqa: E402

GT = [[0.97, 0.50, 0.99, 0.20], [0.96, 0.98, 0.10, 0.30]]


def _write(tmp_path, name, wm, gt=GT, seeds=4, first=200000, names=("a", "b")):
    rows = [{"policy": n, "gt_final_coverage_per_seed": g, "wm_final_coverage_per_seed": w}
            for n, g, w in zip(names, gt, wm)]
    f = tmp_path / name
    f.write_text(json.dumps({"summary": {"seeds": seeds, "first_seed": first}, "policies": rows}))
    return str(f)


def test_full_agreement_answers_every_episode(tmp_path):
    wm = [[0.99, 0.40, 0.97, 0.10], [0.98, 0.20, 0.30, 0.60]]
    r = va.analyse([_write(tmp_path, "s0.json", wm), _write(tmp_path, "s1.json", wm)], margins=[0.0])
    m = r["margins"][0]
    assert m["coverage"] == 1.0 and m["n_answered"] == 8
    single = r["single_seed"][0]
    assert m["kappa"] == pytest.approx(single["kappa"])


def test_disagreement_abstains(tmp_path):
    w0 = [[0.99, 0.40, 0.97, 0.10], [0.98, 0.20, 0.30, 0.60]]
    w1 = [[0.10, 0.40, 0.97, 0.10], [0.98, 0.99, 0.30, 0.60]]      # flips episodes (a,0) and (b,1)
    r = va.analyse([_write(tmp_path, "s0.json", w0), _write(tmp_path, "s1.json", w1)], margins=[0.0])
    m = r["margins"][0]
    assert m["n_answered"] == 6 and m["coverage"] == pytest.approx(6 / 8)


def test_margin_abstains_near_the_threshold():
    gt = np.array([0.99, 0.10])
    wms = np.array([[0.96, 0.20], [0.97, 0.10]])
    assert va.abstain(gt, wms, margin=0.0)["n_answered"] == 2
    m = va.abstain(gt, wms, margin=0.02)
    assert m["n_answered"] == 1 and m["answered_fail"] == 1 and m["false_fail_rate"] is None
    none = va.abstain(gt, wms, margin=0.9)
    assert none["n_answered"] == 0 and none["kappa"] is None


def test_three_seeds_and_the_output_file(tmp_path):
    wm = [[0.99, 0.40, 0.97, 0.10], [0.98, 0.20, 0.30, 0.60]]
    files = [_write(tmp_path, f"s{i}.json", wm) for i in range(3)]
    out = tmp_path / "o.json"
    assert va.main(files + ["--margins", "0", "0.05", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert [m["margin"] for m in res["margins"]] == [0.0, 0.05]
    assert len(res["single_seed"]) == 3 and res["n_episodes"] == 8


def test_mismatched_files_are_refused(tmp_path):
    wm = [[0.99, 0.40, 0.97, 0.10], [0.98, 0.20, 0.30, 0.60]]
    a = _write(tmp_path, "a.json", wm)
    for bad in (_write(tmp_path, "b.json", wm, names=("a", "c")), _write(tmp_path, "c.json", wm, first=900000),
                _write(tmp_path, "d.json", wm, gt=[[0.1] * 4, [0.2] * 4])):
        with pytest.raises(ValueError):
            va.analyse([a, bad])
        assert va.main([a, bad]) == 2
    with pytest.raises(ValueError):
        va.analyse([a])
