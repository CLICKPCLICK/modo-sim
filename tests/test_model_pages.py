# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""scripts/make_model_pages.py (issue #270): one deterministic page per leaderboard row."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_model_pages", ROOT / "scripts" / "make_model_pages.py")
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)


def _fixture(tmp_path, monkeypatch):
    """A one-table leaderboard config over one small result file."""
    res = tmp_path / "results" / "push_t"
    res.mkdir(parents=True)
    pols = [("expert_eps0", 0.9, 0.8), ("expert_eps0.5", 0.5, 0.55), ("dp_a", 0.7, 0.6), ("random", 0.1, 0.12),
            ("hold", 0.1, 0.1)]
    rows = [{"policy": p, "gt_final_coverage": g, "wm_final_coverage": w, "replay_t_err_cm@10/50/100": [1, 2, 3],
             "gt_final_coverage_per_seed": [g, g], "wm_final_coverage_per_seed": [w, w]} for p, g, w in pols]
    summary = {"world_model": "toy", "env_id": "ModoPushT-v0", "protocol": "1.0", "seeds": 2, "horizon": 150,
               "command": "modo-eval --world-model toy --track mixed", "ci95": {"spearman": [0.5, 1.0]},
               "core": {"physics_episode_equivalent": {"pee": 12, "pee_lower_bound": None}}}
    (res / "toy.json").write_text(json.dumps({"summary": summary, "policies": rows}))
    cfg = {"tables": {"mixed-v1": {"columns": [{"title": "World model", "text": "label"},
                                               {"title": "S", "metric": "spearman", "digits": 2}],
                                   "rows": [{"label": "Toy model (`toy.pt`, 1 seed)", "files": ["push_t/toy.json"]},
                                            {"label": "Toy model (`toy.pt`, 1 seed)", "files": ["push_t/toy.json"]}]}}}
    conf = tmp_path / "tables.json"
    conf.write_text(json.dumps(cfg))
    monkeypatch.setattr(mp.lb, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(mp.lb, "CONFIG", conf)


def test_fixture_pages_content_and_unique_names(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    pages = mp.build()
    assert sorted(pages) == ["index.md", "mixed-v1-toy-model-2.md", "mixed-v1-toy-model.md"]
    text = pages["mixed-v1-toy-model.md"]
    assert text.startswith("# Toy model (`toy.pt`, 1 seed)")
    assert "- Spearman, all policies: [0.50, 1.00]" in text
    assert "worth about 12 physics episodes" in text
    assert "modo-eval --world-model toy --track mixed" in text
    assert "| `expert_eps0` | 0.900 | 0.800 | -0.100 |" in text
    assert "research/results/push_t/toy.json" in text
    assert "(mixed-v1-toy-model.md)" in pages["index.md"]


def test_pages_regenerate_deterministically_and_stale_pages_go(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    out = tmp_path / "models"
    out.mkdir()
    (out / "old-row.md").write_text("stale")
    assert mp.main(["--out", str(out)]) == 0
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert "old-row.md" not in first
    assert mp.main(["--out", str(out)]) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


def test_every_real_leaderboard_row_gets_a_page_with_the_leaderboard_numbers():
    pages = mp.build()
    tables = json.loads(mp.lb.CONFIG.read_text(encoding="utf-8"))["tables"]
    assert len(pages) == 1 + sum(len(t["rows"]) for t in tables.values())
    # the per-model page shows the same MMRV as the leaderboard table for a one-file row
    cfg = tables["mixed-v1"]
    row = next(r for r in cfg["rows"] if len(r["files"]) == 1)
    m = mp.lb.file_metrics(mp.lb.load_scores(row["files"][0]), cfg)
    name = f"mixed-v1-{mp.slug(row['label'])}.md"
    assert f"| MMRV | {m['mmrv']:.3f} |" in pages[name]
