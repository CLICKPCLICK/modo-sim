# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Push-T behaviour-cloning pool: BC policies trained on scripted-expert data of different sizes and noise.

Learned policies of graded quality for the ``bc`` track of ``modo-eval``. Like the Push-U pool
(``modo_sim.bench.pushu_pool``) nothing is downloaded: ``build_pool`` makes the policies locally and deterministically.

1. Demonstrations: for each action-noise level, the scripted expert (``ExpertPolicy(noise)``: with probability
   ``noise`` a step's action is a uniform random delta) runs from training start states ``first_seed``,
   ``first_seed + 1``, ... (never the benchmark's dev or test start states). Every episode is kept, solved or not,
   so a higher noise level gives data of lower quality. A smaller dataset is the first episodes of a larger one.
2. Behaviour cloning: the MLP of ``training/train_bc.py`` (state -> delta action) is trained for ``epochs`` epochs
   on each (dataset size, noise) pair with a fixed seed on one CPU thread, and saved in the format
   ``BCPolicyWrapper`` reads.

Work is saved as it goes: each collected episode and each trained checkpoint is written at once, and a stopped run
resumes from what is on disk.

    python -m modo_sim.bench.pusht_bc_pool --out ~/.cache/modo-sim/pusht_bc_pool
"""

from __future__ import annotations

from typing import Any

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ENV_ID = "ModoPushT-v0"
DEFAULTS: dict[str, Any] = {"sizes": (10, 40, 160), "noises": (0.0, 0.3), "first_seed": 0, "max_steps": 300, "epochs": 100,
            "seed": 0, "batch": 256, "lr": 1e-3}


def default_cache() -> Path:
    """``$MODO_CACHE`` or ``~/.cache/modo-sim``, then ``pusht_bc_pool``."""
    return Path(os.environ.get("MODO_CACHE", Path.home() / ".cache" / "modo-sim")) / "pusht_bc_pool"


def normalise(overrides: dict) -> dict:
    s = {**DEFAULTS, **overrides}
    s["sizes"] = tuple(sorted(int(n) for n in s["sizes"]))
    s["noises"] = tuple(sorted(float(x) for x in s["noises"]))
    return s


def checkpoint_name(size: int, noise: float) -> str:
    return f"bc_pusht_n{size}_noise{noise:g}.pt"


def policy_names(sizes, noises) -> list[str]:
    """Names of the pool's policies, in the order ``build_pool`` returns them (noise, then size)."""
    return [Path(checkpoint_name(int(n), float(x))).stem for x in sorted(noises) for n in sorted(sizes)]


def collect_episode(env, pol, seed: int, max_steps: int) -> dict:
    """One expert episode: ``{"seed", "states" (T, 11), "actions" (T, 2), "solved"}`` (actions are executed deltas)."""
    from modo_sim.bench.fidelity import to_delta

    obs, _ = env.reset(seed=seed)
    pol.reset(seed)
    states, actions, solved = [obs["state"]], [], False
    for _ in range(max_steps):
        d = to_delta(pol(states), states[-1][:2], env.backend)
        obs, _, terminated, _, info = env.step(d)
        actions.append(d)
        states.append(obs["state"])
        if terminated or info.get("is_success"):
            solved = True
            break
    return {"seed": seed, "states": np.array(states[:-1], np.float32), "actions": np.array(actions, np.float32),
            "solved": solved}


def collect_demos(noise: float, episodes: int, first_seed: int = 0, max_steps: int = 300,
                  folder: Path | None = None, log=print) -> list[dict]:
    """``episodes`` expert episodes at ``noise``; with ``folder``, each is saved as it finishes and reused later."""
    import gymnasium as gym

    import modo_sim  # noqa: F401  # registers the tasks
    from modo_sim.bench.fidelity import ExpertPolicy

    demos: list[dict] = []
    env = pol = None
    try:
        for k in range(episodes):
            seed = first_seed + k
            path = folder / f"ep{seed:06d}.npz" if folder is not None else None
            if path is not None and path.exists():
                z = np.load(path)
                demos.append({"seed": seed, "states": z["states"], "actions": z["actions"],
                              "solved": bool(z["solved"])})
                continue
            if env is None:
                env = gym.make(ENV_ID, obs_mode="state", action_mode="delta").unwrapped
                pol = ExpertPolicy(noise)
            d = collect_episode(env, pol, seed, max_steps)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, states=d["states"], actions=d["actions"], solved=d["solved"])
                tmp.replace(path)
            demos.append(d)
            if (k + 1) % 10 == 0:
                log(f"noise {noise:g}: {k + 1}/{episodes} episodes")
    finally:
        if env is not None:
            env.close()
    return demos


def build_pool(out_dir: Path | str | None = None, verbose: bool = True, **overrides) -> list[Path]:
    """The pool's checkpoints, made once per setting (resuming any partial run) and then reused.

    ``overrides`` change :data:`DEFAULTS`. Returns the checkpoint paths, noise level by noise level, smallest
    dataset first.
    """
    import torch

    from modo_sim.bench.pushu_pool import settings_key, train_bc

    s = normalise(overrides)
    folder = Path(out_dir or default_cache()) / settings_key(s)
    paths = [folder / checkpoint_name(n, x) for x in s["noises"] for n in s["sizes"]]
    manifest = folder / "manifest.json"
    if manifest.exists() and all(p.exists() for p in paths):
        return paths

    def log(msg: str) -> None:
        if verbose:
            print(f"  pusht bc pool: {msg}", flush=True)

    log(f"building in {folder} (resumes from what is already there)")
    demo_info = {}
    for x in s["noises"]:
        demos = collect_demos(x, max(s["sizes"]), s["first_seed"], s["max_steps"],
                              folder / f"demos_noise{x:g}", log)
        demo_info[f"{x:g}"] = {"solved": int(sum(d["solved"] for d in demos)),
                               "steps": int(sum(len(d["actions"]) for d in demos))}
        for n in s["sizes"]:
            p = folder / checkpoint_name(n, x)
            if p.exists():
                continue
            log(f"training on {n} episodes at noise {x:g}")
            sd = train_bc(demos[:n], (s["epochs"],), s["seed"], s["batch"], s["lr"])[s["epochs"]]
            tmp = p.with_suffix(".tmp")
            torch.save({"state_dict": sd, "chunk": 1, "execute": 1, "env_id": ENV_ID, "episodes": n, "noise": x,
                        "epochs": s["epochs"]}, tmp)
            tmp.replace(p)
    manifest.write_text(json.dumps({
        "env_id": ENV_ID, "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in s.items()},
        "demos": demo_info,
        "checkpoints": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}, indent=1))
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=None, help="Cache folder (default: ~/.cache/modo-sim/pusht_bc_pool).")
    p.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULTS["sizes"]))
    p.add_argument("--noises", type=float, nargs="+", default=list(DEFAULTS["noises"]))
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    a = p.parse_args()
    for path in build_pool(a.out, sizes=a.sizes, noises=a.noises, epochs=a.epochs, seed=a.seed):
        print(path)


if __name__ == "__main__":
    main()
