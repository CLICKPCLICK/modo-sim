# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Cost measurement and the cost-accuracy frontier (issue #477)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from modo_sim.bench import cost
from modo_sim.bench.world_model_api import WorldModelAPI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import cost_frontier as cf  # noqa: E402


class LinearWM(WorldModelAPI):
    """A PyTorch world model with a known cost: one 6x6 linear layer per step (2 * 6 * 6 = 72 FLOPs)."""

    name = "linear test model"
    context = 1

    def __init__(self):
        torch.manual_seed(0)
        self.f = torch.nn.Linear(6, 6, bias=False)
        self.p = np.zeros(6, np.float32)

    def reset(self, frames, actions, states=None):
        self.p = np.zeros(6, np.float32)
        self.p[4] = 1.0
        return self.p[None].copy()

    def step(self, action):
        with torch.no_grad():
            out = self.f(torch.from_numpy(self.p)[None])[0].numpy()
        p = self.p.copy()
        p[:2] = np.clip(p[:2] + 0.001 * np.asarray(action, np.float32), -0.3, 0.3) + 0 * out[:2]
        self.p = p
        return p


def test_costs_from_profile_arithmetic():
    prof = {"components": {"world_model": {"seconds": 6.0}, "pose_reading": {"seconds": 1.0},
                           "imagined_loop": {"seconds": 1.0}, "policy": {"seconds": 100.0},
                           "physics_step": {"seconds": 3.0}, "rendering": {"seconds": 2.0},
                           "observation": {"seconds": 0.5}, "ground_truth_loop": {"seconds": 0.5}},
            "ground_truth": {"rolled_out": 4}, "machine": {"cpu": "x"}, "workers": 1, "batch": False}
    c = cost.costs_from_profile(prof, n_policies=2, seeds=2, horizon=10)
    assert c["imagined_episodes"] == 4
    assert c["seconds_per_imagined_episode"] == pytest.approx(8.0 / 4)      # policy time left out
    assert c["seconds_per_imagined_step"] == pytest.approx(8.0 / 40)
    assert c["world_model_seconds_per_step"] == pytest.approx(6.0 / 40)
    assert c["seconds_per_physics_episode"] == pytest.approx(6.0 / 4)
    with pytest.raises(ValueError):
        cost.costs_from_profile(prof, 0, 2, 10)


def test_measure_on_the_oracle():
    c = cost.measure("oracle", seeds=2, horizon=6, expert_eps=[0.0])
    assert c["imagined_episodes"] == 3 * 2                      # planner, random, hold
    assert c["seconds_per_imagined_episode"] > 0 and c["world_model_seconds_per_step"] > 0
    assert c["setting"]["policies"] == ["expert_eps0", "random", "hold"]
    assert c["machine"]["cpu_count"] >= 1


def test_flops_are_counted_for_pytorch_models_only():
    assert cost.flops_per_step(f"{__name__}:LinearWM", steps=5, starts=1) == pytest.approx(72.0)
    assert cost.flops_per_step("oracle", steps=3, starts=1) is None
    with pytest.raises(ValueError):
        cost.flops_per_step("oracle", steps=0)


def test_frontier():
    pts = [{"label": "cheap bad", "cost": 1, "fidelity": 0.2}, {"label": "mid good", "cost": 5, "fidelity": 0.8},
           {"label": "dear same", "cost": 9, "fidelity": 0.8}, {"label": "dear best", "cost": 20, "fidelity": 0.9},
           {"label": "mid worse", "cost": 6, "fidelity": 0.5}]
    assert cost.frontier(pts) == [True, True, False, True, False]
    assert cost.frontier([{"cost": 1, "fidelity": 1}, {"cost": 1, "fidelity": 1}]) == [True, True]   # ties stay


def test_plot_writes_a_file_and_describes_it(tmp_path):
    pytest.importorskip("matplotlib")                                     # not installed on every CI runner
    pts = [{"label": "a", "cost": 0.01, "fidelity": 0.5}, {"label": "b", "cost": 1.0, "fidelity": 0.9},
           {"label": "c", "cost": 2.0, "fidelity": 0.4}]
    alt = cost.plot(pts, tmp_path / "f.png", "seconds", "Spearman")
    assert (tmp_path / "f.png").stat().st_size > 1000
    assert alt == ("Scatter plot of seconds on a logarithmic x axis against Spearman on the y axis, "
                   "with the frontier marked.")
    assert not any(char.isdigit() for char in alt)


def _result(path: Path, core: float, mmrv: float, first_seed=900000, n=3, names=("p", "q", "r")):
    pol = [{"policy": n_, "gt_final_coverage_per_seed": [0.1] * n} for n_ in names]
    path.write_text(json.dumps({"summary": {"core": {"spearman": core}, "mmrv": mmrv, "first_seed": first_seed,
                                            "horizon": 150}, "policies": pol}))


def test_script_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")                                     # not installed on every CI runner
    root = tmp_path / "repo"
    (root / "r").mkdir(parents=True)
    _result(root / "r" / "o.json", 0.9, 0.01)
    _result(root / "r" / "l1.json", 0.6, 0.05)
    _result(root / "r" / "l2.json", 0.8, 0.03)
    cfg = {"models": [{"label": "oracle", "world_model": "oracle", "results": ["r/o.json"]},
                      {"label": "linear", "world_model": "REQUIRED", "results": ["r/l1.json", "r/l2.json"]}]}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    doc = tmp_path / "doc.md"
    doc.write_text("# x\n\n<!-- cost-frontier -->\nold\n<!-- /cost-frontier -->\n")
    out, plot = tmp_path / "out" / "cf.json", tmp_path / "assets" / "cf.png"
    args = ["--config", str(tmp_path / "cfg.json"), "--root", str(root), "--seeds", "1", "--horizon", "5",
            "--flop-steps", "2", "--out", str(out), "--plot", str(plot), "--doc", str(doc)]
    with pytest.raises(ValueError, match="--model"):
        cf.main(args)
    assert cf.main(args + ["--model", f"linear={__name__}:LinearWM"]) == 0
    res = json.loads(out.read_text())
    by = {r["label"]: r for r in res["rows"]}
    assert by["linear"]["core_spearman"] == pytest.approx(0.7) and by["linear"]["n_results"] == 2
    assert by["linear"]["flops_per_step"] == pytest.approx(72.0) and by["oracle"]["flops_per_step"] is None
    assert plot.exists() and res["alt_text"].startswith("Scatter plot of CPU seconds")
    text = doc.read_text()
    assert "\nold\n" not in text and "](assets/cf.png)" in text and "| linear |" in text
    assert not Path(str(out) + ".partial.json").exists()


def test_script_refuses_mixed_pools(tmp_path):
    root = tmp_path / "repo"
    (root / "r").mkdir(parents=True)
    _result(root / "r" / "a.json", 0.9, 0.01)
    _result(root / "r" / "b.json", 0.9, 0.01, first_seed=200000)
    cfg = {"models": [{"label": "a", "world_model": "oracle", "results": ["r/a.json"]},
                      {"label": "b", "world_model": "oracle", "results": ["r/b.json"]}]}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="same pool"):
        cf.main(["--config", str(tmp_path / "cfg.json"), "--root", str(root), "--doc", "",
                 "--out", str(tmp_path / "o.json"), "--plot", str(tmp_path / "p.png")])
    with pytest.raises(ValueError, match="share the pool"):
        cf.fidelity(["r/a.json", "r/b.json"], root)
    with pytest.raises(ValueError, match="not in the config"):
        cf.main(["--config", str(tmp_path / "cfg.json"), "--root", str(root), "--model", "zzz=oracle"])


def test_shipped_config_is_consistent():
    """The committed config names real result files on one pool, and only the oracle needs no checkpoint."""
    cfg = json.loads(cf.CONFIG.read_text())
    pools = {str(cf.fidelity(m["results"])["pool"]) for m in cfg["models"]}
    assert len(pools) == 1
    assert {m["label"] for m in cfg["models"] if m["world_model"] != "REQUIRED"} == {"physics oracle"}
