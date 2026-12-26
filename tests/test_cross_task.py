# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Cross-task transfer analysis (issue #252) on hand-made result files."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import cross_task as ct  # noqa: E402

POOL = ("expert_eps0", "expert_eps0.25", "expert_eps0.5", "expert_eps0.75", "random", "hold")
GT = (0.95, 0.80, 0.60, 0.40, 0.10, 0.05)


def doc(model, env, wm, protocol="1.0", pool=POOL):
    rows = [{"policy": p, "gt_final_coverage": g, "wm_final_coverage": w,
             "gt_final_coverage_per_seed": [g, min(g + 0.02, 1.0)], "wm_final_coverage_per_seed": [w, min(w + 0.02, 1.0)]}
            for p, g, w in zip(pool, GT, wm)]
    return {"summary": {"world_model": model, "env_id": env, "protocol_version": protocol, "seeds": 2},
            "policies": rows}


def test_reference_change_bias_and_flips():
    docs = [doc("wm_a", "ModoPushT-v0", GT),                                   # perfect in domain
            doc("wm_a", "ModoPushL-v0", (0.50, 0.70, 0.60, 0.40, 0.10, 0.05))]   # under-rates the clean planner
    r = ct.analyse(docs)
    t, ref = r["models"]["wm_a"]["ModoPushL-v0"], r["models"]["wm_a"]["ModoPushT-v0"]
    assert ref["spearman"] == pytest.approx(1.0) and "spearman_change" not in ref
    assert t["spearman_change"] == pytest.approx(t["spearman"] - 1.0) and t["spearman_change"] < 0
    assert t["worst_policy"] == "expert_eps0" and t["bias"]["expert_eps0"] == pytest.approx(-0.45)
    flips = {(p["better_in_physics"], p["worse_in_physics"]) for p in t["flipped_pairs"]}
    assert flips == {("expert_eps0", "expert_eps0.25"), ("expert_eps0", "expert_eps0.5")}
    assert t["kappa"] is not None and "kappa_change" in t
    assert r["flipped_for_every_model"]["ModoPushL-v0"] == [["expert_eps0", "expert_eps0.25"],
                                                             ["expert_eps0", "expert_eps0.5"]]
    lines = ct.table(r)
    assert any("ModoPushL-v0" in x and "expert_eps0 (-0.450)" in x for x in lines)


def test_ties_are_not_flips():
    rows = doc("m", "ModoPushT-v0", (0.95, 0.96, 0.60, 0.40, 0.10, 0.05))["policies"]
    rows[1]["gt_final_coverage"] = 0.94                                       # physics gap 0.01 < TIE
    assert ct.flipped_pairs(rows) == []


def test_incomparable_files_are_refused():
    with pytest.raises(ValueError, match="different protocols"):
        ct.analyse([doc("m", "ModoPushT-v0", GT), doc("m", "ModoPushL-v0", GT, protocol="v0.2")])
    with pytest.raises(ValueError, match="two result files"):
        ct.analyse([doc("m", "ModoPushT-v0", GT), doc("m", "ModoPushT-v0", GT)])
    with pytest.raises(ValueError, match="different policy pools"):
        ct.analyse([doc("m", "ModoPushT-v0", GT), doc("m", "ModoPushL-v0", GT[:5], pool=POOL[:5])])


def test_cli(tmp_path, capsys):
    files = []
    for env in ("ModoPushT-v0", "ModoPushU-v0"):
        f = tmp_path / f"{env}.json"
        f.write_text(json.dumps(doc("wm_a", env, GT)))
        files.append(str(f))
    assert ct.main(["--results", *files, "--out", str(tmp_path / "a.json")]) == 0
    assert "| wm_a | ModoPushU-v0 | 1.000 | +0.000 |" in capsys.readouterr().out
    assert set(json.loads((tmp_path / "a.json").read_text())["models"]["wm_a"]) == {"ModoPushT-v0", "ModoPushU-v0"}


def test_notebook_is_pinned_and_cleared():
    import re

    nb = json.loads((Path(__file__).resolve().parents[1] / "research/notebooks/runs/kaggle_cross_task_transfer_cpu.ipynb")
                    .read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert re.search(r"git checkout -q [0-9a-f]{40}\b", src)
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in nb["cells"] if c["cell_type"] == "code")
    assert "os.replace(out + '.part', out)" in src            # resumable: only finished runs count as done


def test_models_are_told_apart_by_file_name(tmp_path, capsys):
    files = []
    for name in ("kit", "wm_big_mix20_s1"):
        for env in ("ModoPushT-v0", "ModoPushL-v0"):
            f = tmp_path / f"fidelity_{name}_on_{env}_planner6_30seeds_p10.json"
            f.write_text(json.dumps(doc("wm", env, GT)))           # both checkpoints are called wm.pt
            files.append(str(f))
    assert ct.label_from_path(Path(files[0])) == "kit" and ct.label_from_path(Path("other.json")) is None
    assert ct.main(["--results", *files]) == 0
    out = capsys.readouterr().out
    assert "| kit | ModoPushL-v0 |" in out and "| wm_big_mix20_s1 | ModoPushL-v0 |" in out
