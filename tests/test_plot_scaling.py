# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Scaling-study collection and plot (issue #245) on hand-made sweep points."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import plot_scaling as ps  # noqa: E402

GT = (0.95, 0.80, 0.60, 0.40, 0.10, 0.05)


def _point(root, name, episodes, width, wm, seeds=30, score=True):
    d = root / name
    d.mkdir(parents=True)
    (d / "point.json").write_text(json.dumps({"episodes": episodes, "train_episodes": episodes - 50,
                                              "dyn_width": width, "seed": 0, "dyn_steps": 30000}))
    if score:
        rows = [{"policy": f"p{i}", "gt_final_coverage": g, "wm_final_coverage": w,
                 "gt_final_coverage_per_seed": [g, g], "wm_final_coverage_per_seed": [w, w]}
                for i, (g, w) in enumerate(zip(GT, wm))]
        (d / "fidelity.json").write_text(json.dumps({"summary": {"protocol_version": "1.0", "seeds": seeds,
                                                                 "first_seed": 200000, "horizon": 150,
                                                                 "env_id": "ModoPushT-v0"}, "policies": rows}))


def test_collect_plot_and_pending(tmp_path, capsys):
    _point(tmp_path, "w128_e1000", 1000, 128, (0.4, 0.5, 0.6, 0.3, 0.1, 0.05))
    _point(tmp_path, "w128_e5000", 5000, 128, GT)
    _point(tmp_path, "w256_e1000", 1000, 256, (0.9, 0.5, 0.6, 0.4, 0.1, 0.05))
    _point(tmp_path, "w256_e5000", 5000, 256, GT, score=False)
    res = ps.collect(tmp_path)
    assert [p["name"] for p in res["points"]] == ["w128_e1000", "w128_e5000", "w256_e1000"]
    assert res["pending"] == ["w256_e5000"]
    by = {p["name"]: p for p in res["points"]}
    assert by["w128_e5000"]["spearman"] == pytest.approx(1.0) and by["w128_e5000"]["kappa"] == pytest.approx(1.0)
    assert by["w128_e1000"]["spearman"] < by["w256_e1000"]["spearman"] < 1.0
    assert by["w128_e1000"]["dyn_steps"] == 30000                          # every setting of the point is kept
    pytest.importorskip("matplotlib")                                     # not installed on every CI runner
    out = tmp_path / "s.png"
    assert ps.main(["--points", str(tmp_path), "--out", str(out), "--json", str(tmp_path / "s.json")]) == 0
    assert out.stat().st_size > 1000 and "not scored yet: w256_e5000" in capsys.readouterr().out
    assert json.loads((tmp_path / "s.json").read_text())["scoring"]["seeds"] == 30


def test_points_scored_differently_are_refused(tmp_path):
    _point(tmp_path, "a", 1000, 128, GT)
    _point(tmp_path, "b", 2000, 128, GT, seeds=2)
    with pytest.raises(ValueError, match="scored differently"):
        ps.collect(tmp_path)


def test_notebook_is_pinned_cleared_and_resumable():
    import re

    nb = json.loads((Path(__file__).resolve().parents[1] / "research/notebooks/runs/kaggle_scaling_study_gpu.ipynb")
                    .read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert re.search(r"COMMIT = '[0-9a-f]{40}'", src) and "git checkout -q {COMMIT}" in src
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in nb["cells"] if c["cell_type"] == "code")
    assert "--checkpoint-every" in src and "fidelity.json.part" in src and "point.json" in src
