# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Few-shot adaptation (issue #470) on a tiny local fixture: collection, fine-tuning, resume, verdicts."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("few_shot_adaptation", ROOT / "benchmarks" / "few_shot_adaptation.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("fs")
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "2", "--first-seed", "0", "--max-steps", "20", "--workers", "1",
                        "--out", str(d / "data")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    r = subprocess.run([sys.executable, str(ROOT / "training" / "train_ensemble_dynamics.py"), "--data",
                        str(d / "data"), "--out", str(d / "ens.pt"), "--members", "2", "--steps", "20",
                        "--batch", "16"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    return d


def test_policy_spec_and_flags():
    assert fs.parse_policy("chase:0") == ("chase", 0.0) and fs.policy_name(("chase", 0.0)) == "chase_eps0"
    assert fs.fidelity_flag(("cem", 0.5)) == ["--cem-eps", "0.5"]
    with pytest.raises(ValueError):
        fs.fidelity_flag(("random",))


def test_collection_never_touches_dev_seeds(tmp_path):
    with pytest.raises(ValueError, match="dev start states"):
        fs.collect(("chase", 0.0), 5, 199_998, tmp_path)


def test_collect_fine_tune_and_resume(base, tmp_path):
    eps = fs.collect(("chase", 0.0), 2, 100_000, tmp_path / "episodes", horizon=15)
    assert len(eps) == 2
    with np.load(eps[0]) as z:
        assert z["state"].shape == (16, 11) and z["action"].shape == (15, 2) and int(z["seed"]) == 100_000
    mtime = eps[0].stat().st_mtime
    assert fs.collect(("chase", 0.0), 2, 100_000, tmp_path / "episodes", horizon=15)[0].stat().st_mtime == mtime
    k0 = fs.fine_tune(base / "ens.pt", base / "data", [], tmp_path / "k0.pt", steps=5, batch=8)
    k2 = fs.fine_tune(base / "ens.pt", base / "data", eps, tmp_path / "k2.pt", steps=5, batch=8)
    a, b = torch.load(k0, weights_only=False), torch.load(k2, weights_only=False)
    assert a["extra_episodes"] == 0 and b["extra_episodes"] == 2
    base_st = torch.load(base / "ens.pt", weights_only=False)
    assert np.allclose(b["x_mu"], base_st["x_mu"])              # the base normalisation is kept
    assert fs.fine_tune(base / "ens.pt", base / "data", eps, tmp_path / "k2.pt", steps=5).stat().st_mtime == \
        k2.stat().st_mtime                                          # resumed, not retrained


def test_score_skips_done_runs(tmp_path):
    calls = []

    def fake(cmd, check, env):
        calls.append(cmd)
        Path(cmd[cmd.index("--out") + 1]).write_text("{}")

    out = tmp_path / "f.json"
    fs.score(tmp_path / "ck.pt", ("chase", 0.0), 4, out, "state:x:Y", "MODO_ENSEMBLE_CKPT", runner=fake)
    fs.score(tmp_path / "ck.pt", ("chase", 0.0), 4, out, "state:x:Y", "MODO_ENSEMBLE_CKPT", runner=fake)
    assert len(calls) == 1 and "--chase-eps" in calls[0] and calls[0][calls[0].index("--split") + 1] == "dev"


def test_policy_verdicts_known_agreement():
    gt = [0.99, 0.99, 0.5, 0.5, 0.99, 0.2]
    wm = [0.99, 0.5, 0.5, 0.5, 0.99, 0.2]            # one true success missed: false-fail 1/3, no false pass
    res = {"policies": [{"policy": "chase_eps0", "gt_final_coverage_per_seed": gt, "wm_final_coverage_per_seed": wm}]}
    v = fs.policy_verdicts(res, "chase_eps0", resamples=200)
    assert v["false_fail_rate"] == pytest.approx(1 / 3, abs=1e-4) and v["false_pass_rate"] == 0
    assert v["true_pass_rate"] == pytest.approx(0.5) and v["mean_gap"] == pytest.approx(-0.49 / 6, abs=1e-4)
    assert v["kappa_ci95"][0] <= v["kappa"] <= v["kappa_ci95"][1]
    with pytest.raises(ValueError):
        fs.policy_verdicts(res, "cem_eps0")


def test_main_requires_the_zero_shot_control(tmp_path):
    with pytest.raises(SystemExit):
        fs.main(["--base-ckpt", "x", "--base-data", "y", "--shots", "5", "20", "--out-dir", str(tmp_path)])
