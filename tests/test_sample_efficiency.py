# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Sample-efficiency sweep (#432): two data sizes, resume, plot."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import pytest  # noqa: E402

import sample_efficiency as se  # noqa: E402


@pytest.mark.slow
def test_two_sizes_and_resume(tmp_path):
    data = tmp_path / "data"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "6", "--first-seed", "0", "--max-steps", "30", "--workers", "1",
                        "--out", str(data)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    out = tmp_path / "sweep"
    args = ["--data", str(data), "--out", str(out), "--sizes", "2", "5", "--k", "2", "--pool", "quick",
            "--seeds", "2", "--horizon", "20", "--workers", "1", "--bootstrap", "20"]
    assert se.main(args) == 0
    res = json.loads((out / "sample_efficiency.json").read_text())
    assert [r["train_episodes"] for r in res["by_size"]] == [2, 5]
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        pass
    else:
        assert (out / "sample_efficiency.png").exists()
    stamp = {p: p.stat().st_mtime_ns for p in out.glob("*/fidelity.json")}
    assert len(stamp) == 2
    assert se.main(args) == 0            # resume: nothing is re-run
    assert {p: p.stat().st_mtime_ns for p in out.glob("*/fidelity.json")} == stamp
    assert se.main(["--out", str(out), "--plot-only", "--bootstrap", "20"]) == 0
