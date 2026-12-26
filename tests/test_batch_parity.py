# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Every policy kind gives the same benchmark result with and without --batch (issue #108).

``--batch`` runs one policy copy per start state side by side (``clone_policy``). A copy that shares planner
state with another one changes the world-model numbers, so every kind of ``make_policy`` is run both ways here,
and the copies are checked to share no mutable state.
"""

import numpy as np
import pytest
import torch

import mujoco

from modo_sim.bench import fidelity as fb
from modo_sim.bench.world_model_api import WorldModelAPI

SEEDS, HORIZON = 3, 6


class StandInBatchedWM(WorldModelAPI):
    """A cheap natively batched world model: the pusher follows the action and drags the block a little.

    The block moves with every action (more when the pusher is close), so the score depends on each action and a
    copy that acts on another episode's plan shows up in the coverage.

    Each episode's numbers depend only on its own inputs, and the batched and single code paths do the same
    float operations, so any difference between batch=True and batch=False comes from the policies.
    """

    name = "stand-in-batched"
    context = 1
    batched = True
    privileged = True   # reads the start pose from the true state, so no image reader is needed

    @staticmethod
    def _pose(states):
        return np.concatenate([states[..., 0:2], states[..., 4:6], states[..., 6:8]], -1).astype(np.float64)

    @staticmethod
    def _advance(p, a):
        p = p.copy()
        p[..., 0:2] = np.clip(p[..., 0:2] + a * 0.02, -0.3, 0.3)
        near = np.linalg.norm(p[..., 0:2] - p[..., 2:4], axis=-1, keepdims=True) < 0.06
        p[..., 2:4] = p[..., 2:4] + a * 0.004 + near * a * 0.01
        return p

    def reset(self, frames, actions, states=None):
        self.p = self._pose(states[-1])
        return self._pose(states).astype(np.float32)

    def step(self, action):
        self.p = self._advance(self.p, np.asarray(action, np.float64))
        return self.p.astype(np.float32)

    def reset_batch(self, frames, actions, states=None):
        self.P = self._pose(states[:, -1])
        return self._pose(states).astype(np.float32)

    def step_batch(self, actions):
        self.P = self._advance(self.P, np.asarray(actions, np.float64))
        return self.P.astype(np.float32)


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """Tiny Diffusion Policy and BC checkpoints in the real file formats (random weights)."""
    from modo_sim.policies.bc import MLPPolicy
    from modo_sim.policies.diffusion import DiffusionPolicy, Normalizer

    d = tmp_path_factory.mktemp("ck")
    torch.manual_seed(0)
    lo = torch.cat([-torch.ones(1, 11), torch.ones(1, 11)])
    dp = DiffusionPolicy(Normalizer(lo), Normalizer(lo[:, :2]), 11, 2, 2, 8, 4, dims=(8, 16))
    torch.save({"config": {"obs_horizon": 2, "pred_horizon": 8, "action_horizon": 4, "dims": [8, 16]},
                "state_dict": dp.state_dict()}, d / "dp_tiny.pt")
    bc = MLPPolicy(11, 2)
    torch.save({"state_dict": bc.state_dict(), "chunk": 1, "execute": 1}, d / "bc_tiny.pt")
    gbc = MLPPolicy(15, 2)   # goal-conditioned BC: 11-D state + 4 goal features
    torch.save({"state_dict": gbc.state_dict()}, d / "gbc_tiny.pt")
    return d / "dp_tiny.pt", d / "bc_tiny.pt", _lerobot_tiny(d), d / "gbc_tiny.pt", _ppo_tiny(d)


def _ppo_tiny(d):
    """An untrained Stable-Baselines3 PPO snapshot, or None without stable-baselines3."""
    try:
        from stable_baselines3 import PPO
    except ImportError:
        return None
    import gymnasium as gym

    env = gym.make("ModoPushT-v0", obs_mode="state")
    PPO("MultiInputPolicy", env, n_steps=64, batch_size=32, seed=0, device="cpu").save(str(d / "ppo_tiny.zip"))
    env.close()
    return d / "ppo_tiny.zip"


def _lerobot_tiny(d):
    """A randomly initialised LeRobot Diffusion Policy saved with save_pretrained, or None without lerobot."""
    try:
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy as LRDiffusion
    except ImportError:
        return None
    cfg = DiffusionConfig(input_features={"observation.state": PolicyFeature(FeatureType.STATE, (2,)),
                                          "observation.environment_state": PolicyFeature(FeatureType.ENV, (11,))},
                          output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))}, horizon=16,
                          n_action_steps=8, n_obs_steps=2, down_dims=(16, 32), num_inference_steps=2, device="cpu")
    try:
        policy = LRDiffusion(cfg)
    except ImportError:   # lerobot without its diffusion extra
        return None
    policy.save_pretrained(d / "lerobot_tiny")
    return d / "lerobot_tiny"


def kind_specs(checkpoints) -> dict[str, tuple | None]:
    dp, bc, lr, gbc, ppo = checkpoints
    return {"dp": ("dp", str(dp)), "bc": ("bc", str(bc)), "expert": ("expert", 0.5), "cem": ("cem", 0.5),
            "chase": ("chase", 0.5), "sched": ("sched", "burst", 1.0), "mpc": ("mpc", 8, 4),
            "random": ("random",), "hold": ("hold",), "lerobot": None if lr is None else ("lerobot", str(lr)),
            "gbc": ("gbc", str(gbc)), "ppo": None if ppo is None else ("ppo", str(ppo))}


def _spec(checkpoints, kind):
    spec = kind_specs(checkpoints)[kind]
    if spec is None:
        pytest.skip(f"{kind}: optional dependency not installed")
    return spec


def test_every_kind_is_covered(checkpoints):
    assert set(kind_specs(checkpoints)) == set(fb.POLICY_KINDS)   # a new kind must be added to kind_specs
    assert set(fb.STATEFUL_KINDS) <= set(fb.POLICY_KINDS)
    with pytest.raises(ValueError, match="unknown policy kind"):
        fb.make_policy(("teleport", 1.0))


@pytest.mark.parametrize("kind", fb.POLICY_KINDS)
def test_batch_and_single_give_the_same_result(kind, checkpoints, monkeypatch, tmp_path):
    spec = _spec(checkpoints, kind)
    cfg = {"world_model": f"{__name__}:StandInBatchedWM", "seeds": SEEDS, "first_seed": 200_000, "horizon": HORIZON,
           "matched": True, "in_step": True, "gt_cache": str(tmp_path), "env_id": "ModoPushT-v0", "velocity": "diff"}
    monkeypatch.setenv("MODO_ALLOW_PRIVILEGED", "1")
    single = fb.evaluate_policy(spec, {**cfg, "batch": False})
    batched = fb.evaluate_policy(spec, {**cfg, "batch": True})
    assert single["gt_final_coverage_per_seed"] == batched["gt_final_coverage_per_seed"]
    assert single["wm_final_coverage_per_seed"] == batched["wm_final_coverage_per_seed"], kind


_MUTABLE = (fb.MujocoBackend, mujoco.MjData, np.random.Generator, list, dict)


def _mutable_parts(obj, depth=0, seen=None):
    """ids of the mutable objects reachable from a policy's attributes (simulators, data, generators, queues)."""
    seen = set() if seen is None else seen
    out = {}
    if depth > 4 or id(obj) in seen or isinstance(obj, (torch.nn.Module, torch.Tensor, np.ndarray, str, bytes)):
        return out
    seen.add(id(obj))
    for name, v in getattr(obj, "__dict__", {}).items():
        if isinstance(v, _MUTABLE):
            out[f"{name}@{depth}"] = id(v)
        if hasattr(v, "__dict__") and not isinstance(v, (fb.MujocoBackend, mujoco.MjData, mujoco.MjModel)):
            out.update({f"{name}.{k}": i for k, i in _mutable_parts(v, depth + 1, seen).items()})
    return out


@pytest.mark.parametrize("kind", fb.POLICY_KINDS)
def test_clone_shares_no_mutable_state(kind, checkpoints):
    spec = _spec(checkpoints, kind)
    pol = fb.make_policy(spec)
    clone = fb.clone_policy(spec, pol)
    pol.reset(200_000)
    clone.reset(200_001)
    a, b = _mutable_parts(pol), _mutable_parts(clone)
    shared = {k for k in a.keys() & b.keys() if a[k] == b[k]}
    assert not shared, f"{kind}: clone shares {sorted(shared)}"


def test_copy_copy_of_a_planner_would_be_caught(checkpoints):
    import copy

    pol = fb.make_policy(("expert", 0.5))
    clone = copy.copy(pol)
    pol.reset(200_000)
    clone.reset(200_001)
    a, b = _mutable_parts(pol), _mutable_parts(clone)
    assert {k for k in a.keys() & b.keys() if a[k] == b[k]}   # the check above would fail for copy.copy
