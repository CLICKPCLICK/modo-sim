# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Write docs/env-spaces.md: the observation and action spaces of every registered Modo environment (issue #455).

    python scripts/make_env_spaces.py            # rewrite the page
    python scripts/make_env_spaces.py --check    # exit 1 if the page is out of date

Shapes, dtypes, bounds, episode lengths, control steps and action step sizes are read from the environments
themselves (``gym.make`` with ``obs_mode="state"``, so no renderer is needed). Only the meaning and units of each
state value and action are written here, in ``STATE_LAYOUTS`` and ``ACTIONS``, from the environments' code; the
script refuses to write the page if a layout's length differs from the state size an environment reports.
``tests/test_env_spaces_doc.py`` fails when an environment changes without the page being regenerated.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import warnings

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "env-spaces.md"

PUSHER = [("pusher x", "m"), ("pusher y", "m"), ("pusher vx", "m/s"), ("pusher vy", "m/s")]


def _block(name: str) -> list[tuple[str, str]]:
    return [(f"{name} x", "m"), (f"{name} y", "m"), (f"{name} cos yaw", "-"), (f"{name} sin yaw", "-"),
            (f"{name} vx", "m/s"), (f"{name} vy", "m/s"), (f"{name} yaw rate", "rad/s")]


# state layouts, from the code that builds each state vector
STATE_LAYOUTS: dict[str, list[tuple[str, str]]] = {
    # ModoPushTEnv._build_state_vector: backend.get_proprio_state() then get_t_block_state()
    "push": PUSHER + _block("block"),
    # ModoPushTwoEnv._build_state_vector: the Push-T state, then the second block
    "push_two": PUSHER + _block("block 1") + _block("block 2"),
    # ModoArmReachEnv._state: qpos, qvel of the five joints, tip position, target position
    "arm_reach": [(f"joint {j} position", "rad") for j in ("rotation", "pitch", "elbow", "wrist pitch", "wrist roll")]
    + [(f"joint {j} velocity", "rad/s") for j in ("rotation", "pitch", "elbow", "wrist pitch", "wrist roll")]
    + [("tip x", "m"), ("tip y", "m"), ("tip z", "m"), ("target x", "m"), ("target y", "m"), ("target z", "m")],
    # ModoPickPlaceEnv._state: hand xyz, finger opening, cube xyz, cube quaternion wxyz, target xy
    "pick_place": [("hand x", "m"), ("hand y", "m"), ("hand z", "m"), ("finger opening", "m"),
                   ("cube x", "m"), ("cube y", "m"), ("cube z", "m"),
                   ("cube quaternion w", "-"), ("cube quaternion x", "-"), ("cube quaternion y", "-"),
                   ("cube quaternion z", "-"), ("target x", "m"), ("target y", "m")],
}
LAYOUT_OF = {"ModoArmReach-v0": "arm_reach", "ModoPickPlace-v0": "pick_place", "ModoPickPlace-v1": "pick_place",
             "ModoPushTwo-v0": "push_two"}   # every other environment: "push"


def _action_text(env_id: str, env) -> list[str]:
    """What each action entry does, with the step size read from the code."""
    if env_id == "ModoArmReach-v0":
        step = importlib.import_module("modo_sim.env.arm_reach").JOINT_STEP
        return [f"changes of the five joint position targets (rotation, pitch, elbow, wrist pitch, wrist roll); "
                f"1.0 moves a target by {step:g} rad per control step"]
    if env_id.startswith("ModoPickPlace"):
        step = importlib.import_module("modo_sim.env.pick_place").HAND_STEP
        return [f"`action[:3]`: hand target moves by `action * {step * 100:g} cm` in x, y and z",
                "`action[3]`: gripper, -1 closed and +1 fully open"]
    scale = env.backend.action_scale
    mode = getattr(env, "action_mode", "delta")
    if mode != "delta":
        return [f"absolute pusher target in action mode {mode!r}"]
    who = "the arm's tool (inverse kinematics turns it into joint targets)" if env_id == "ModoArmPushT-v0" \
        else "the pusher"
    return [f"planar delta of {who}: target = current position + action x {scale:g} m "
            "(`action_mode=\"position\"` instead maps [-1, 1] onto the workspace)"]


def _control_step(env_id: str, env) -> float:
    """Seconds of simulated time per ``step``: MuJoCo timestep x substeps."""
    if env_id == "ModoArmReach-v0":
        return env.model.opt.timestep * importlib.import_module("modo_sim.env.arm_reach").N_SUBSTEPS
    if env_id.startswith("ModoPickPlace"):
        return env.model.opt.timestep * env.n_substeps
    return env.backend.model.opt.timestep * env.n_substeps


def _num(x: float) -> str:
    if np.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{float(x):.6g}"


def _bounds(box) -> str:
    lo, hi = np.asarray(box.low, dtype=float).ravel(), np.asarray(box.high, dtype=float).ravel()
    if np.all(lo == lo[0]) and np.all(hi == hi[0]):
        return f"[{_num(lo[0])}, {_num(hi[0])}] each"
    return "per value, see the table"


def describe(env_id: str) -> dict:
    """Everything the page says about one environment, read from the environment."""
    spec = gym.registry[env_id]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = gym.make(env_id, obs_mode="state")
    try:
        u = env.unwrapped
        state = env.observation_space["state"]
        layout = STATE_LAYOUTS[LAYOUT_OF.get(env_id, "push")]
        if len(layout) != state.shape[0]:
            raise SystemExit(f"{env_id}: state has {state.shape[0]} values but the layout in "
                             f"scripts/make_env_spaces.py lists {len(layout)}; update STATE_LAYOUTS")
        lo, hi = np.asarray(state.low, float), np.asarray(state.high, float)
        a = env.action_space
        return {
            "id": env_id,
            "entry_point": spec.entry_point,
            "max_episode_steps": spec.max_episode_steps,
            "control_step_ms": round(_control_step(env_id, u) * 1000, 6),
            "state_shape": tuple(state.shape), "state_dtype": str(state.dtype), "state_bounds": _bounds(state),
            "state_rows": [(i, name, unit, _num(lo[i]), _num(hi[i])) for i, (name, unit) in enumerate(layout)],
            "action_shape": tuple(a.shape), "action_dtype": str(a.dtype), "action_bounds": _bounds(a),
            "action_text": _action_text(env_id, u),
        }
    finally:
        env.close()


def registered_ids() -> list[str]:
    """The ``Modo*`` ids that ``import modo_sim`` registers, read in a fresh process: variants registered at run time
    (for example the physics shifts of ``modo_sim.bench.shift``) are not environments of their own."""
    import subprocess

    code = "import gymnasium as gym, modo_sim; print('\\n'.join(sorted(k for k in gym.registry if k.startswith('Modo'))))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT)
    return [line for line in out.stdout.splitlines() if line.startswith("Modo")]


def render_page() -> str:
    import modo_sim  # noqa: F401 - registers the environments

    ids = registered_ids()
    out = ["# Observation and action spaces",
           "",
           "<!-- generated by scripts/make_env_spaces.py; do not edit by hand -->",
           "",
           "Exact spaces of every registered Modo environment, read from the code. Every environment returns a "
           "dict observation. `obs_mode=\"state\"` gives `{\"state\"}`; `obs_mode=\"rgb_state\"` adds `\"rgb\"`, "
           "a (128, 128, 3) uint8 camera frame (other sizes through `width` and `height`). Actions are float32 in "
           "[-1, 1]. The declared bounds of a state space are what the Gymnasium space says, not the physical range "
           "of a value. Task rules, rewards and success are in [Tasks](tasks.md).",
           "",
           "| Environment | State | Action | Steps per episode | Control step |",
           "| --- | --- | --- | --- | --- |"]
    infos = [describe(e) for e in ids]
    for d in infos:
        out.append(f"| [`{d['id']}`](#{d['id'].lower()}) | {d['state_shape'][0]} | {d['action_shape'][0]} | "
                   f"{d['max_episode_steps']} | {d['control_step_ms']:g} ms |")
    for d in infos:
        out += ["", f"## {d['id']}", "",
                f"Class `{d['entry_point']}`. Episodes are truncated after {d['max_episode_steps']} steps of "
                f"{d['control_step_ms']:g} ms.", "",
                f"**Action** `Box{d['action_shape']}`, {d['action_dtype']}, {d['action_bounds']}:", ""]
        out += [f"- {t}" for t in d["action_text"]]
        out += ["", f"**Observation** `state`: `Box{d['state_shape']}`, {d['state_dtype']}, declared bounds "
                f"{d['state_bounds']}.", ""]
        if d["state_bounds"].endswith("each"):
            out += ["| Index | Value | Unit |", "| --- | --- | --- |"]
            out += [f"| {i} | {name} | {unit} |" for i, name, unit, _, _ in d["state_rows"]]
        else:
            out += ["| Index | Value | Unit | Low | High |", "| --- | --- | --- | --- | --- |"]
            out += [f"| {i} | {name} | {unit} | {lo} | {hi} |" for i, name, unit, lo, hi in d["state_rows"]]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="Exit 1 if docs/env-spaces.md is out of date.")
    args = p.parse_args(argv)
    page = render_page()
    if args.check:
        current = PAGE.read_text(encoding="utf-8") if PAGE.exists() else ""
        if current != page:
            print("docs/env-spaces.md is out of date: run python scripts/make_env_spaces.py", file=sys.stderr)
            return 1
        print("docs/env-spaces.md is up to date")
        return 0
    PAGE.write_text(page, encoding="utf-8")
    print(f"wrote {PAGE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
