# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Gymnasium environments and registration for Modo."""

from typing import Any

from gymnasium.envs.registration import register, registry

from modo_sim.env.base_env import ModoEnv, ModoPushTEnv
from modo_sim.env.pick_place import ModoPickPlaceEnv, PickPlaceExpert
from modo_sim.physics.mujoco_backend import (
    INSERT_SCENE_PATH,
    PUSH_L_SCENE_PATH,
    PUSH_T_CONTACT_SCENE_PATH,
    PUSH_T_PATCHES_SCENE_PATH,
    PUSH_T_POSTS_SCENE_PATH,
    PUSH_U_SCENE_PATH,
)

if "ModoPushT-v0" not in registry:
    register(
        id="ModoPushT-v0",
        entry_point="modo_sim.env.base_env:ModoPushTEnv",
        max_episode_steps=300,
    )

if "ModoPushL-v0" not in registry:
    register(
        id="ModoPushL-v0",
        entry_point="modo_sim.env.base_env:ModoPushTEnv",
        max_episode_steps=300,
        kwargs={"xml_path": str(PUSH_L_SCENE_PATH)},
    )

if "ModoPushTPosts-v0" not in registry:
    register(
        id="ModoPushTPosts-v0",
        entry_point="modo_sim.env.base_env:ModoPushTEnv",
        max_episode_steps=300,
        kwargs={"xml_path": str(PUSH_T_POSTS_SCENE_PATH)},
    )

if "ModoPushTContact-v0" not in registry:
    # Push-T with elliptic friction cones and torsional friction (condim 4) at the block's contacts with the pusher and rails.
    register(
        id="ModoPushTContact-v0",
        entry_point="modo_sim.env.base_env:ModoPushTEnv",
        max_episode_steps=300,
        kwargs={"xml_path": str(PUSH_T_CONTACT_SCENE_PATH)},
    )

if "ModoPushTPatches-v0" not in registry:
    # [EXPERIMENTAL] Push-T on a table with a high-friction and a low-friction patch (push_t_patches.xml).
    register(
        id="ModoPushTPatches-v0",
        entry_point="modo_sim.env.base_env:ModoPushTEnv",
        max_episode_steps=300,
        kwargs={"xml_path": str(PUSH_T_PATCHES_SCENE_PATH)},
    )

if "ModoArmPushT-v0" not in registry:
    # [EXPERIMENTAL] Push-T pushed by an SO-ARM100 arm (scaled to reach the table) through inverse kinematics.
    register(
        id="ModoArmPushT-v0",
        entry_point="modo_sim.env.arm_push_t:ModoArmPushTEnv",
        max_episode_steps=300,
    )

if "ModoArmReach-v0" not in registry:
    # [EXPERIMENTAL] the SO-ARM100 reaching a random target with joint position control (issue #61); not a benchmark task.
    register(
        id="ModoArmReach-v0",
        entry_point="modo_sim.env.arm_reach:ModoArmReachEnv",
        max_episode_steps=200,
    )

if "ModoPushShape-v0" not in registry:
    # [EXPERIMENTAL] Push-T with a generated polyomino block (4 to 6 cells), one shape per shape_seed.
    register(
        id="ModoPushShape-v0",
        entry_point="modo_sim.env.push_shape:ModoPushShapeEnv",
        max_episode_steps=300,
    )

if "ModoInsert-v0" not in registry:
    # [EXPERIMENTAL] Planar peg insertion: push the T's stem into a slot with 4 mm of clearance per side.
    register(
        id="ModoInsert-v0",
        entry_point="modo_sim.env.insert:ModoInsertEnv",
        max_episode_steps=300,
        kwargs={"xml_path": str(INSERT_SCENE_PATH)},
    )

if "ModoPushTwo-v0" not in registry:
    # [EXPERIMENTAL] Two T blocks and two targets: success when both are covered (multi-object contact).
    register(
        id="ModoPushTwo-v0",
        entry_point="modo_sim.env.push_two:ModoPushTwoEnv",
        max_episode_steps=600,
    )

if "ModoPushU-v0" not in registry:
    # Fourth push shape: a U (base bar and two arms, same area as the T). Same API and state layout.
    register(
        id="ModoPushU-v0",
        entry_point="modo_sim.env.base_env:ModoPushTEnv",
        max_episode_steps=300,
        kwargs={"xml_path": str(PUSH_U_SCENE_PATH)},
    )

if "ModoPushTGoal-v0" not in registry:
    # Push-T with the target position and yaw drawn from the reset seed.
    register(
        id="ModoPushTGoal-v0",
        entry_point="modo_sim.env.goal_env:ModoPushTGoalEnv",
        max_episode_steps=300,
    )

if "ModoPickPlace-v0" not in registry:
    # 0.8.0 success rule: released means no two-finger contact. Kept unchanged for existing results.
    register(
        id="ModoPickPlace-v0",
        entry_point="modo_sim.env.pick_place:ModoPickPlaceEnv",
        max_episode_steps=250,
        kwargs={"release_width": None},
    )
if "ModoPickPlace-v1" not in registry:
    # From 0.8.1: success also needs the fingers at least 3 cm open, so a cube still pinched never counts.
    register(
        id="ModoPickPlace-v1",
        entry_point="modo_sim.env.pick_place:ModoPickPlaceEnv",
        max_episode_steps=250,
    )


def __getattr__(name: str) -> Any:
    """``ModoRPCServer`` and ``RPCConfig`` moved to ``examples/rpc_server.py`` (deprecated here, issue #147)."""
    if name in ("ModoRPCServer", "RPCConfig"):
        import importlib

        return getattr(importlib.import_module("modo_sim.env.rpc_server"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Tasks of other installed packages (entry point modo_sim.envs, issue #481); built-in ids are never replaced.
from modo_sim.plugins import register_envs as _register_plugin_envs  # noqa: E402

_register_plugin_envs()


def scene_path(env_id: str) -> str | None:
    """MJCF scene of a registered Modo task (``None`` means the default Push-T scene)."""
    import gymnasium as gym

    return gym.spec(env_id).kwargs.get("xml_path")


__all__ = [
    "scene_path",
    "ModoEnv",
    "ModoPushTEnv",
    "ModoPickPlaceEnv",
    "PickPlaceExpert",
]
