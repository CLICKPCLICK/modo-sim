# Copyright 2026 Junhao Chen (@yisuanwang), SIGS, Tsinghua University
# SPDX-License-Identifier: Apache-2.0
"""Opt-in control-mapping action-gain intervention for Phase 1 evaluation on ModoPushT-v0.

This module is intentionally kept standalone and OUTSIDE ``modo_sim/bench/shift.py`` and
``modo_sim/env/__init__.py`` so that default ``ModoPushT-v0``, Protocol 1.0, ``shift.py``,
``docs/api-surface.json``, existing tracks, and leaderboard behavior remain completely untouched.

It registers ``ModoPushTActionGain0p5-v0`` (``action_scale = ACTION_SCALE * 0.5``) paired with its
matched MuJoCo physics reference ``ActionGainPhysicsOracle``. Policies still emit normalized
position actions that the benchmark converts to delta actions via nominal ``ACTION_SCALE = 0.02``;
both ``ActionGainPushTEnv`` and ``ActionGainPhysicsOracle`` receive that exact converted delta
command and apply the ``0.5`` gain identically.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from gymnasium.envs.registration import register, registry
import numpy as np

from modo_sim.bench.world_model_api import PhysicsOracle
from modo_sim.env.base_env import ModoPushTEnv
from modo_sim.physics.mujoco_backend import ACTION_SCALE

DEFAULT_ACTION_GAIN: float = 0.5
ACTION_GAIN_ENV_ID: str = "ModoPushTActionGain0p5-v0"

PHASE1_CONDITIONS: tuple[str, ...] = ("nominal", "slippery", "sticky", "action_gain_0p5")

CONDITION_SPECS: dict[str, dict[str, Any]] = {
    "nominal": {
        "condition": "nominal",
        "env_id": "ModoPushT-v0",
        "action_gain": 1.0,
        "intervention_type": "none",
        "physics_reference_name": "oracle_physics",
        "physics_reference_spec": "oracle",
        "physics_reference_description": (
            "PhysicsOracle on nominal ModoPushT-v0 (default push_t.xml, ACTION_SCALE=0.02 m)"
        ),
        "description": "Nominal ModoPushT-v0 physics (default push_t.xml, ACTION_SCALE=0.02 m).",
    },
    "slippery": {
        "condition": "slippery",
        "env_id": "ModoPushTShiftSlippery-v0",
        "action_gain": 1.0,
        "intervention_type": "combined_frictionloss_and_damping",
        "physics_reference_name": "oracle_physics",
        "physics_reference_spec": "oracle",
        "physics_reference_description": (
            "PhysicsOracle on ModoPushTShiftSlippery-v0 (combined t_x, t_y, t_yaw "
            "frictionloss and damping x0.3)"
        ),
        "description": (
            "Combined friction-loss and damping intervention via SHIFTS['slippery']: "
            "t_x, t_y, t_yaw frictionloss and damping scaled by 0.3x (not friction alone)."
        ),
    },
    "sticky": {
        "condition": "sticky",
        "env_id": "ModoPushTShiftSticky-v0",
        "action_gain": 1.0,
        "intervention_type": "combined_frictionloss_and_damping",
        "physics_reference_name": "oracle_physics",
        "physics_reference_spec": "oracle",
        "physics_reference_description": (
            "PhysicsOracle on ModoPushTShiftSticky-v0 (combined t_x, t_y, t_yaw "
            "frictionloss and damping x3.0)"
        ),
        "description": (
            "Combined friction-loss and damping intervention via SHIFTS['sticky']: "
            "t_x, t_y, t_yaw frictionloss and damping scaled by 3.0x (not friction alone)."
        ),
    },
    "action_gain_0p5": {
        "condition": "action_gain_0p5",
        "env_id": ACTION_GAIN_ENV_ID,
        "action_gain": DEFAULT_ACTION_GAIN,
        "intervention_type": "control_mapping_action_gain",
        "physics_reference_name": "oracle_physics_action_gain_0p5",
        "physics_reference_spec": "benchmarks.phase1_action_gain:ActionGainPhysicsOracle0p5",
        "physics_reference_description": (
            "Matched ActionGainPhysicsOracle on ModoPushTActionGain0p5-v0 "
            "(action_scale=ACTION_SCALE*0.5=0.01 m; receives nominal converted delta commands)"
        ),
        "description": (
            "Control-mapping action-gain intervention: executed pusher step gain scaled by 0.5x "
            "(action_scale=0.01 m vs nominal 0.02 m) while policies and WorldModelAPI share the "
            "exact same nominal converted delta actions."
        ),
    },
}


def gain_tag(gain: float) -> str:
    """Format a positive gain float into an identifier-safe tag (e.g. 0.5 -> '0p5')."""
    val = float(gain)
    if val <= 0.0:
        raise ValueError(f"action_gain must be > 0, got {gain!r}")
    return f"{val:g}".replace(".", "p")


def action_gain_env_id(gain: float = DEFAULT_ACTION_GAIN) -> str:
    """Gymnasium environment ID for a given action-gain multiplier."""
    return f"ModoPushTActionGain{gain_tag(gain)}-v0"


class ActionGainPushTEnv(ModoPushTEnv):
    """Opt-in Push-T environment applying a deterministic multiplier to ``backend.action_scale``.

    The visual scene, reset distribution, observation space, action space bounds, and 50 Hz control
    rate are identical to ``ModoPushT-v0``. Only ``backend.action_scale`` is scaled by
    ``action_gain``, so converted delta actions in ``[-1, 1]^2`` displace the pusher target by
    ``action_gain * ACTION_SCALE`` metres per step.
    """

    def __init__(self, action_gain: float = DEFAULT_ACTION_GAIN, **kwargs: Any) -> None:
        gain = float(action_gain)
        if gain <= 0.0:
            raise ValueError(f"action_gain must be > 0, got {action_gain!r}")
        super().__init__(**kwargs)
        self.action_gain = gain
        self.backend.action_scale = ACTION_SCALE * self.action_gain


def register_action_gain(gain: float = DEFAULT_ACTION_GAIN, env_id: str | None = None) -> str:
    """Idempotently register ``ActionGainPushTEnv`` under ``env_id`` and return the ID."""
    g = float(gain)
    if g <= 0.0:
        raise ValueError(f"action_gain must be > 0, got {gain!r}")
    target_id = env_id or action_gain_env_id(g)
    if target_id in registry:
        existing = registry[target_id]
        existing_gain = existing.kwargs.get("action_gain")
        if existing_gain is None or abs(float(existing_gain) - g) > 1e-12:
            raise ValueError(
                f"Gymnasium id {target_id!r} is already registered with action_gain={existing_gain!r}, "
                f"cannot re-register with {g!r}"
            )
        return target_id
    register(
        id=target_id,
        entry_point="benchmarks.phase1_action_gain:ActionGainPushTEnv",
        max_episode_steps=300,
        kwargs={"action_gain": g},
    )
    return target_id


class ActionGainPhysicsOracle(PhysicsOracle):
    """Matched MuJoCo physics reference for ``ActionGainPushTEnv``.

    Receives the exact same converted delta action (converted using nominal ``ACTION_SCALE = 0.02``)
    as any ``WorldModelAPI`` and applies ``action_scale = ACTION_SCALE * action_gain`` identically
    to ``ActionGainPushTEnv``.
    """

    def __init__(
        self,
        xml_path: str | Path | None = None,
        action_gain: float = DEFAULT_ACTION_GAIN,
        true_velocity: bool = False,
    ) -> None:
        g = float(action_gain)
        if g <= 0.0:
            raise ValueError(f"action_gain must be > 0, got {action_gain!r}")
        super().__init__(xml_path=xml_path, true_velocity=true_velocity)
        self.action_gain = g
        self.b.action_scale = ACTION_SCALE * self.action_gain
        suffix = "_true_velocity" if self.true_velocity else ""
        self.name = f"oracle_physics_action_gain_{gain_tag(g)}{suffix}"


class ActionGainPhysicsOracle0p5(ActionGainPhysicsOracle):
    """Zero-argument matched physics oracle for ``ModoPushTActionGain0p5-v0`` (``action_gain=0.5``)."""

    def __init__(self) -> None:
        super().__init__(xml_path=None, action_gain=DEFAULT_ACTION_GAIN, true_velocity=False)


def register_condition_env(condition: str) -> str:
    """Register (if needed) and return the Gymnasium ``env_id`` for a Phase 1 condition."""
    if condition not in CONDITION_SPECS:
        raise ValueError(f"Unknown Phase 1 condition {condition!r}; expected one of {PHASE1_CONDITIONS}")
    if condition == "nominal":
        import modo_sim  # noqa: F401

        return "ModoPushT-v0"
    if condition in ("slippery", "sticky"):
        from modo_sim.bench.shift import register_shift

        return register_shift(condition)
    if condition == "action_gain_0p5":
        return register_action_gain(DEFAULT_ACTION_GAIN, ACTION_GAIN_ENV_ID)
    raise ValueError(f"Unhandled condition {condition!r}")


CACHE_META_FILENAME = ".phase1_gt_cache_meta.json"


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf/-Inf) to ``None`` for strict RFC 8259 JSON."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json_value(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def dumps_strict_json(obj: Any, indent: int = 2) -> str:
    """Serialize ``obj`` to strict standard JSON with ``allow_nan=False`` (non-finite floats -> ``null``)."""
    return json.dumps(sanitize_json_value(obj), indent=indent, allow_nan=False) + "\n"


def assert_gt_cache_condition_isolated(
    cache_dir: Path | str,
    condition: str,
    env_id: str,
    action_gain: float = 1.0,
) -> Path:
    """Guarantee a GT-cache directory is bound to one (condition, env_id, action_gain) tuple.

    Writes ``.phase1_gt_cache_meta.json`` on first use and fails loudly with ``ValueError`` if an
    existing cache directory created for another condition or ``env_id`` (for example nominal
    ``ModoPushT-v0``) is passed for ``action_gain_0p5``. Also refuses a cache directory that
    already contains bare nominal ``ModoPushT-v0`` ``.npz`` entries when ``env_id != "ModoPushT-v0"``
    and no metadata file is present.
    """
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    meta_path = path / CACHE_META_FILENAME
    expected: dict[str, Any] = {
        "condition": str(condition),
        "env_id": str(env_id),
        "action_gain": float(action_gain),
    }
    if meta_path.exists():
        stored = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            stored.get("condition") != expected["condition"]
            or stored.get("env_id") != expected["env_id"]
            or abs(float(stored.get("action_gain", -1.0)) - expected["action_gain"]) > 1e-12
        ):
            raise ValueError(
                f"GT cache isolation error in {path}: cache is bound to {stored!r} "
                f"but requested for {expected!r}. Use a separate cache directory per condition."
            )
    else:
        existing_npz = sorted(p.name for p in path.glob("*.npz"))
        if env_id != "ModoPushT-v0":
            prefix = f"{env_id}__"
            foreign = [name for name in existing_npz if not name.startswith(prefix)]
            if foreign:
                raise ValueError(
                    f"GT cache isolation error in {path}: found non-{env_id} cache entries "
                    f"(e.g. {foreign[0]!r}); refusing to mix nominal/other trajectories with {condition!r}."
                )
        meta_path.write_text(dumps_strict_json(expected, indent=2), encoding="utf-8")
    return path


__all__ = [
    "ACTION_GAIN_ENV_ID",
    "CACHE_META_FILENAME",
    "CONDITION_SPECS",
    "DEFAULT_ACTION_GAIN",
    "PHASE1_CONDITIONS",
    "ActionGainPhysicsOracle",
    "ActionGainPhysicsOracle0p5",
    "ActionGainPushTEnv",
    "action_gain_env_id",
    "assert_gt_cache_condition_isolated",
    "dumps_strict_json",
    "gain_tag",
    "register_action_gain",
    "register_condition_env",
    "sanitize_json_value",
]
