# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
import numpy as np

from modo_sim.env.pick_place import (
    CUBE_HALF, GOAL_Z, STAGES, ModoPickPlaceEnv, PickPlaceExpert, furthest_stage, stage_of,
)


def state(hand, fingers, cube, target=(0.1, 0.1)) -> np.ndarray:
    return np.array([*hand, fingers, *cube, 1.0, 0.0, 0.0, 0.0, *target], np.float32)


def test_stage_rules() -> None:
    far = state((0.2, -0.2, 0.1), 0.04, (0.0, 0.0, CUBE_HALF))
    assert STAGES[stage_of(far)] == "none"
    assert STAGES[stage_of(state((0.005, 0.0, 0.03), 0.04, (0.0, 0.0, CUBE_HALF)))] == "reach"
    assert STAGES[stage_of(state((0.005, 0.0, 0.03), 0.02, (0.0, 0.0, CUBE_HALF)))] == "grasp"
    assert STAGES[stage_of(state((0.0, 0.0, 0.10), 0.02, (0.0, 0.0, 0.09)))] == "lift"
    assert STAGES[stage_of(state((0.1, 0.1, 0.10), 0.02, (0.1, 0.1, 0.09)))] == "carry"
    assert STAGES[stage_of(state((0.1, 0.1, 0.06), 0.02, (0.1, 0.1, GOAL_Z)))] == "place"
    assert STAGES[stage_of(state((0.1, 0.1, 0.06), 0.035, (0.1, 0.1, GOAL_Z)))] == "release"
    assert furthest_stage([far, state((0.1, 0.1, 0.06), 0.02, (0.1, 0.1, GOAL_Z)), far]) == STAGES.index("place")


def test_expert_episode_passes_every_stage_in_order() -> None:
    env = ModoPickPlaceEnv(obs_mode="state")
    obs, _ = env.reset(seed=200001)
    pol = PickPlaceExpert(0.0, seed=0)
    seen, info = [stage_of(obs["state"])], {}
    for _ in range(200):
        obs, _, terminated, _, info = env.step(pol(obs["state"]))
        seen.append(stage_of(obs["state"]))
        if terminated:
            break
    env.close()
    firsts = [seen.index(k) for k in range(1, len(STAGES))]
    assert info["is_success"] and firsts == sorted(firsts) and max(seen) == STAGES.index("release")


def test_benchmark_result_has_a_stage_confusion_table(tmp_path) -> None:
    """End to end with an untrained world model: the table is filled and existing fields are unchanged."""
    import torch

    from modo_sim.bench import pick_place_fidelity as ppf
    from modo_sim.neural.world_model import ModoWorldModel, WorldModelConfig

    torch.manual_seed(0)
    path = tmp_path / "wm.pt"
    ModoWorldModel(WorldModelConfig(task="pick_place", action_dim=4, width=16, latent_channels=4,
                                    dyn_width=32, dyn_blocks=1)).save(path)
    names = list(ppf.benchmark_policies())[:2]
    res = ppf.run(str(path), seeds=2, horizon=30, policies=names, log=lambda *_: None)
    sc = res["summary"]["stage_confusion"]
    assert sc["stages"] == list(STAGES) and sc["all"]["n"] == 4
    assert np.array(sc["all"]["matrix"]).shape == (len(STAGES), len(STAGES))
    for r in res["policies"]:
        assert len(r["gt_stage_per_seed"]) == len(r["wm_stage_per_seed"]) == 2
        assert {"gt_success", "wm_success", "gt_progress", "wm_progress"} <= set(r)
