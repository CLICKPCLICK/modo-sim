# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""LeRobot policies as a benchmark policy family (issue #165): randomly initialised, no Hub download."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
pytest.importorskip("diffusers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: E402
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: E402

from modo_sim.bench.lerobot_policy import PUSHT_PX, LeRobotPolicy  # noqa: E402
from modo_sim.bench.policies import POLICY_KINDS, STATEFUL_KINDS, make_policy  # noqa: E402


def _random_policy(**kw):
    torch.manual_seed(0)
    cfg = DiffusionConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (2,)),
                        "observation.environment_state": PolicyFeature(FeatureType.ENV, (11,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        horizon=16, n_action_steps=8, n_obs_steps=2, down_dims=(32, 64), num_inference_steps=4, device="cpu", **kw)
    return DiffusionPolicy(cfg)


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    d = tmp_path_factory.mktemp("lr") / "dp"
    _random_policy().save_pretrained(d)
    return d


def test_registered_as_a_stateful_kind():
    assert "lerobot" in POLICY_KINDS and "lerobot" in STATEFUL_KINDS


def test_folder_loads_through_make_policy_and_acts_reproducibly(saved):
    pol = make_policy(("lerobot", str(saved)))
    assert isinstance(pol, LeRobotPolicy) and pol.name == "lerobot_dp"
    s = np.zeros(11, np.float32)
    s[6] = 1.0

    def run(seed):
        pol.reset(seed)
        return np.array([pol([s] * (t + 1)) for t in range(20)])      # crosses two action chunks
    a, b = run(3), run(3)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (20, 2) and np.all(np.abs(a) <= 1)
    assert not np.array_equal(a, run(4))


def test_observation_keys_and_conventions():
    pol = LeRobotPolicy(_random_policy())
    s = np.arange(11, dtype=np.float32) / 100
    obs = pol.observation(s)
    assert set(obs) == {"observation.state", "observation.environment_state"}
    np.testing.assert_allclose(obs["observation.state"][0].numpy(), s[:2])
    g = LeRobotPolicy(_random_policy(), convention="gym_pusht")
    np.testing.assert_allclose(g._pos_to_policy(np.array([0.0, 0.0])), [PUSHT_PX / 2] * 2)
    np.testing.assert_allclose(g._action_to_modo(np.array([PUSHT_PX, 0.0])), [1.0, 1.0])   # right, top
    np.testing.assert_allclose(g._action_to_modo(g._pos_to_policy(np.array([0.1, -0.2])) * 1.0),
                               np.array([0.1, -0.2]) / g.limit, atol=1e-5)
    with pytest.raises(ValueError):
        LeRobotPolicy(_random_policy(), convention="pixels")


def test_rendered_image_input(monkeypatch):
    pol = LeRobotPolicy(_random_policy())
    from modo_sim.physics.mujoco_backend import MujocoBackend

    pol._backend, pol.image_keys = MujocoBackend(), ["observation.image"]
    s = np.zeros(11, np.float32)
    s[6] = 1.0
    img = pol._render(s, (3, 96, 96))
    assert tuple(img.shape) == (3, 96, 96) and 0.0 <= float(img.min()) and float(img.max()) <= 1.0


def test_batch_and_single_rollouts_agree(saved):
    from modo_sim.bench.fidelity import run_benchmark

    kw = dict(extra_specs=[("lerobot", str(saved))], references=False, seeds=2, horizon=12, bootstrap=0)
    single = run_benchmark("oracle", batch=False, **kw)
    batched = run_benchmark("oracle", batch=True, **kw)
    for a, b in zip(single["policies"], batched["policies"]):
        assert a["policy"] == b["policy"] == "lerobot_dp"
        assert a["gt_final_coverage_per_seed"] == b["gt_final_coverage_per_seed"]
        assert a["wm_final_coverage_per_seed"] == b["wm_final_coverage_per_seed"]
