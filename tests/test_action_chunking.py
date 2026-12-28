# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Execution horizon of chunking policies (issue #492): wrapper, spec and the comparison script."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from modo_sim.bench.policies import ExecutionHorizonPolicy, make_policy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import action_chunking as ac  # noqa: E402
from control_rate import base_name  # noqa: E402


@pytest.fixture(scope="module")
def dp_path(tmp_path_factory):
    """A tiny Diffusion Policy checkpoint with random weights: predicts 8 actions, executes 4."""
    from modo_sim.policies.diffusion import DiffusionPolicy, Normalizer

    torch.manual_seed(0)
    pol = DiffusionPolicy(Normalizer(torch.randn(64, 11)), Normalizer(torch.rand(64, 2) * 2 - 1), 11, 2, 2, 8, 4,
                          (8, 16, 32), True)
    path = tmp_path_factory.mktemp("dp") / "dp_tiny.pt"
    torch.save({"state_dict": pol.state_dict(), "step": 0,
                "config": {"obs_horizon": 2, "pred_horizon": 8, "action_horizon": 4, "dims": [8, 16, 32]}}, path)
    return path


@pytest.fixture(scope="module")
def bc_path(tmp_path_factory):
    """A tiny chunked behaviour-cloning checkpoint: predicts 6 actions, executes 2."""
    from modo_sim.policies.bc import MLPPolicy

    torch.manual_seed(1)
    m = MLPPolicy(11, 12)                     # the wrapper builds the default network size
    path = tmp_path_factory.mktemp("bc") / "bc_tiny.pt"
    torch.save({"state_dict": m.state_dict(), "chunk": 6, "execute": 2}, path)
    return path


def _states(n, seed=0):
    rng = np.random.default_rng(seed)
    S = rng.normal(0, 0.05, (n, 11)).astype(np.float32)
    S[:, 6], S[:, 7] = 1.0, 0.0
    return list(S)


def _actions(pol, n=12, seed=7):
    pol.reset(seed)
    hist, out = [], []
    for s in _states(n):
        hist.append(s)
        out.append(np.asarray(pol(hist)).copy())
    return np.stack(out)


def _count_plans(pol, n=16):
    inner = pol.inner if isinstance(pol, ExecutionHorizonPolicy) else pol
    if hasattr(inner, "pol"):                                   # Diffusion Policy
        calls = []
        real = inner.pol.act
        inner.pol.act = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    else:                                                       # behaviour cloning
        calls = []
        real_m = inner.model
        inner.model = lambda x: (calls.append(1), real_m(x))[1]
    _actions(pol, n)
    return len(calls)


@pytest.mark.parametrize("kind", ["dp", "bc"])
def test_default_horizon_reproduces_the_policy_exactly(kind, dp_path, bc_path):
    path = dp_path if kind == "dp" else bc_path
    plain, wrapped = make_policy((kind, str(path))), make_policy(("chunk", 4 if kind == "dp" else 2, kind, str(path)))
    assert wrapped.name == plain.name and wrapped.fingerprint == plain.fingerprint
    np.testing.assert_array_equal(_actions(plain), _actions(wrapped))


@pytest.mark.parametrize("kind,n,want", [("dp", 1, 16), ("dp", 4, 4), ("dp", 8, 2), ("bc", 1, 16), ("bc", 2, 8),
                                         ("bc", 6, 3)])
def test_policy_replans_after_n_actions(kind, n, want, dp_path, bc_path):
    path = dp_path if kind == "dp" else bc_path
    assert _count_plans(make_policy(("chunk", n, kind, str(path))), 16) == want


def test_other_horizons_are_named_apart_and_share_the_first_plan(dp_path):
    plain = make_policy(("dp", str(dp_path)))
    p8 = make_policy(("chunk", 8, "dp", str(dp_path)))
    assert p8.name == "dp_tiny@exec8" and p8.fingerprint == f"exec8:{plain.fingerprint}"
    a4, a8 = _actions(plain), _actions(p8)
    np.testing.assert_array_equal(a4[:4], a8[:4])      # the same seed draws the same first chunk
    assert base_name(p8.name) == "dp_tiny" and base_name("expert_eps0@25Hz") == "expert_eps0"


def test_bad_horizons_are_refused(dp_path):
    with pytest.raises(ValueError, match="between 1 and"):
        make_policy(("chunk", 9, "dp", str(dp_path)))
    with pytest.raises(ValueError, match="between 1 and"):
        make_policy(("chunk", 0, "dp", str(dp_path)))
    with pytest.raises(ValueError, match="does not predict action chunks"):
        make_policy(("chunk", 4, "expert", 0.0))


def test_pool_wrapping():
    specs = ac.pool_specs(["a.pt"], ["b.pt"], [0.0], True)
    assert ac.wrap(specs, ac.DEFAULT) == specs
    assert ac.wrap(specs, 4) == [("chunk", 4, "dp", "a.pt"), ("chunk", 4, "bc", "b.pt"), ("expert", 0.0),
                                 ("random",), ("hold",)]


def test_script_end_to_end_and_default_matches_the_benchmark(tmp_path, monkeypatch, dp_path):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    out = tmp_path / "ac"
    args = ["--world-model", "oracle", "--policies", str(dp_path), "--expert-eps", "0", "--seeds", "2",
            "--horizon", "10", "--horizons", "1", "8", "--bootstrap", "0", "--quiet", "--out-dir", str(out)]
    assert ac.main(args) == 0
    cmp = json.loads((out / "action_chunking.json").read_text())
    assert set(cmp["horizons"]) == {"0", "1", "8"} and cmp["base"] == "default"
    assert cmp["horizons"]["0"]["execute"] == "default" and cmp["horizons"]["8"]["execute"] == 8
    assert cmp["policies"] == ["dp_tiny", "expert_eps0", "hold", "random"]
    assert cmp["horizons"]["0"]["physics_vs_base"]["rank_moves"] == {}
    r8 = json.loads((out / "exec_8.json").read_text())
    assert {r["policy"] for r in r8["policies"]} == {"dp_tiny@exec8", "expert_eps0", "random", "hold"}
    assert r8["summary"]["action_chunking"]["execute"] == 8
    # the default setting is the benchmark as it is
    from modo_sim.bench.fidelity import run_benchmark
    plain = run_benchmark("oracle", policies=[str(dp_path)], expert_eps=[0], seeds=2, horizon=10, bootstrap=0,
                          verbose=False)
    r0 = json.loads((out / "exec_default.json").read_text())
    for a, b in zip(sorted(plain["policies"], key=lambda r: r["policy"]), sorted(r0["policies"], key=lambda r: r["policy"])):
        assert a["policy"] == b["policy"]
        assert a["gt_final_coverage_per_seed"] == b["gt_final_coverage_per_seed"]
    # a second run reuses the per-setting results
    (out / "exec_8.json").write_text(json.dumps({**r8, "marker": True}))
    assert ac.main(args) == 0
    assert json.loads((out / "exec_8.json").read_text())["marker"] is True


def test_script_needs_a_learned_policy(tmp_path):
    with pytest.raises(SystemExit):
        ac.main(["--world-model", "oracle", "--out-dir", str(tmp_path)])
