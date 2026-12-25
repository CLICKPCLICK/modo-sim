# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Training seeds must not be benchmark start states (issue #141)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from modo_sim.bench.splits import seed_overlaps

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_seed_leakage", ROOT / "scripts" / "check_seed_leakage.py")
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)


def test_overlaps_are_reported_as_ranges():
    ov = seed_overlaps(list(range(199_998, 200_003)) + [200_010, 900_000, 950_000], dev_starts=50, test_starts=10)
    assert ov == {"dev": [(200_000, 200_002), (200_010, 200_010)], "test": [(900_000, 900_000)]}
    assert seed_overlaps(range(0, 1000)) == {"dev": [], "test": []}
    assert seed_overlaps(range(700_000, 700_100)) == {"dev": [], "test": []}


def _dataset(folder, seeds, branches=None):
    folder.mkdir()
    meta = {"episodes": [{"seed": s} for s in seeds], **({"branches_per_run": branches} if branches else {})}
    (folder / "metadata.json").write_text(json.dumps(meta))


def test_script_on_datasets_and_seed_ranges(tmp_path, capsys):
    _dataset(tmp_path / "ok", range(0, 20))
    _dataset(tmp_path / "bad", [5, 200_001, 900_002])
    _dataset(tmp_path / "branches", [200_000 * 10 + j for j in range(10)], branches=10)   # reset seed 200000
    assert cl.dataset_seeds(tmp_path / "branches") == [200_000]
    assert cl.main([str(tmp_path / "ok"), "--seeds", "0-99", "700000-700009"]) == 0
    assert cl.main([str(tmp_path / "bad")]) == 1
    out = capsys.readouterr().out
    assert "200001 " not in out and "dev start states (200001)" in out and "test start states (900002)" in out
    assert cl.main([str(tmp_path / "branches")]) == 1
    assert cl.main(["--seeds", "199990-200005"]) == 1


def test_generator_warns_but_does_not_fail(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "1", "--first-seed", "200000", "--max-steps", "3", "--workers", "1",
                        "--out", str(tmp_path / "d")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "warning: seeds 200000 are dev start states" in r.stderr
    assert cl.main([str(tmp_path / "d")]) == 1
