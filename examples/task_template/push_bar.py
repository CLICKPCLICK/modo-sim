# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Task template: a new pushing task in one file and one scene (docs/tutorials/new-task.md, issue #447).

The four parts of a task:

1. **Scene** (``push_bar.xml``): Push-T's scene with a straight 20 x 4.4 cm bar as the block and the target.
2. **Environment class** (``PushBarEnv``): Push-T's environment with this scene. The state, actions, reset and
   reward are Push-T's, so every Modo tool works with it.
3. **Success rule** (``SUCCESS_COVERAGE``): the share of the target the block must cover. A bar is symmetric, so
   this example uses 0.90 instead of Push-T's 0.95.
4. **Scripted expert** (``make_expert``): Push-T's planner, which reads the block's boxes from the physics
   backend and so plans for any two-box block.

Use it::

    import gymnasium as gym
    import push_bar                    # registers MyPushBar-v0
    env = gym.make("MyPushBar-v0", obs_mode="state")

Copy this folder, rename the task and edit the scene to make your own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gymnasium.envs.registration import register, registry

from modo_sim.env.base_env import ModoPushTEnv
from modo_sim.experts import PushTExpert

ENV_ID = "MyPushBar-v0"
SCENE = Path(__file__).with_name("push_bar.xml")
SUCCESS_COVERAGE = 0.90     # success: the bar covers at least 90% of its target
MAX_STEPS = 300             # 6 s at 50 Hz, as Push-T


class PushBarEnv(ModoPushTEnv):
    """Push a straight bar onto its target. Push-T's state, actions and reward; a 0.90 coverage success rule."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("success_coverage", SUCCESS_COVERAGE)
        kwargs.setdefault("xml_path", str(SCENE))   # the registration also passes it, so tools can find the scene
        super().__init__(**kwargs)


def make_expert(env: Any, **kwargs: Any) -> PushTExpert:
    """The scripted expert for this task: Push-T's planner on this task's physics backend."""
    return PushTExpert(env.unwrapped.backend, **kwargs)


def register_task() -> None:
    """Register ``MyPushBar-v0`` with Gymnasium (safe to call more than once)."""
    if ENV_ID not in registry:
        register(id=ENV_ID, entry_point=f"{__name__}:PushBarEnv", max_episode_steps=MAX_STEPS,
                 kwargs={"xml_path": str(SCENE)})


register_task()
