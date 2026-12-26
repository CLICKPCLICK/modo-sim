# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The faster expert planner gives exactly the same actions (issue #146)."""
import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import modo_sim  # noqa: F401
from modo_sim.experts import PushTExpert

REFERENCE = Path(__file__).resolve().parent / "data" / "expert_actions_reference.npz"


class ExhaustiveExpert(PushTExpert):
    """The search as it was before the speed-up: every push depth simulates its own approach."""

    def _best_plan(self):
        best = None
        contacts = self.fine_contacts if self._fine else self.coarse_contacts
        for contact, normal in contacts:
            for route in ("direct", "short_way", "long_way"):
                for depth in self.push_depths:
                    result = self._rollout(contact, normal, route, depth)
                    if result is not None and (best is None or result[0] < best[0]):
                        best = result
        return best


def test_same_plans_as_the_exhaustive_search_on_240_states():
    env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta").unwrapped
    n_states = n_plans = 0
    for seed in range(200000, 200004):
        env.reset(seed=seed)
        fast, slow = PushTExpert(env.backend), ExhaustiveExpert(env.backend)
        for _ in range(60):
            if not fast._plan:   # a replanning state: both searches must return the same plan
                fast._fine = slow._fine = fast._keypoint_error(env.backend.data) < fast.fine_threshold
                a, b = fast._best_plan(), slow._best_plan()
                assert (a is None) == (b is None)
                if a is not None:
                    assert a[0] == b[0] and len(a[1]) == len(b[1])
                    assert all(np.array_equal(x, y) for x, y in zip(a[1], b[1]))
                n_plans += 1
            act_fast, act_slow = fast(), slow()
            assert np.array_equal(act_fast, act_slow)
            env.step(act_fast)
            n_states += 1
    env.close()
    assert n_states == 240 and n_plans >= 5


@pytest.mark.skipif(sys.platform != "linux", reason="reference recorded on Linux; MuJoCo differs in the last digits elsewhere")
def test_actions_match_the_stored_reference():
    ref = np.load(REFERENCE)
    if mujoco.__version__ != str(ref["mujoco"]):
        pytest.skip(f"reference made with MuJoCo {ref['mujoco']}, this environment has {mujoco.__version__}")
    env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta").unwrapped
    acts = []
    for seed in ref["seeds"]:
        env.reset(seed=int(seed))
        ex = PushTExpert(env.backend)
        for _ in range(int(ref["steps"])):
            a = ex()
            acts.append(a)
            env.step(a)
    env.close()
    np.testing.assert_array_equal(np.array(acts), ref["actions"])     # 480 actions recorded before the speed-up
