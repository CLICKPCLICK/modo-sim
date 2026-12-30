# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Policy pool of the Push-U track: behaviour-cloning checkpoints built from scripted-expert demonstrations.

The Push-T Diffusion Policy checkpoints in the Fidelity Kit were trained on the T and are weak on the U, so the
Push-U track gets its own learned policies. They are not downloaded: ``build_pool`` makes them locally and
deterministically, in two steps, and caches the result.

1. Demonstrations: the scripted expert (planning on the Push-U scene) runs from training start states
   ``first_seed``, ``first_seed + 1``, ... (never the benchmark's dev or test start states) until
   ``episodes`` successful episodes are collected. Each step stores the state and the executed delta action.
2. Behaviour cloning: the MLP of ``training/train_bc.py`` (state -> delta action) is trained on them with a fixed
   seed on one CPU thread; snapshots after ``epochs`` (for example 5, 20, 60 and 200 epochs) give learned policies
   of graded quality, saved in the format ``BCPolicyWrapper`` reads.

Together with the scripted expert at graded noise and the random and hold references, they make the
``pushu`` track of ``modo-eval``.

    python -m modo_sim.bench.pushu_pool --out ~/.cache/modo-sim/pushu_pool
"""

from __future__ import annotations

from typing import Any

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ENV_ID = "ModoPushU-v0"
DEFAULTS: dict[str, Any] = {"episodes": 40, "first_seed": 0, "max_steps": 300, "epochs": (5, 20, 60, 200), "seed": 0,
            "batch": 256, "lr": 1e-3}


def default_cache() -> Path:
    """Where ``modo-eval`` keeps the pool: ``$MODO_CACHE`` or ``~/.cache/modo-sim``, then ``pushu_pool``."""
    return Path(os.environ.get("MODO_CACHE", Path.home() / ".cache" / "modo-sim")) / "pushu_pool"


def settings_key(settings: dict) -> str:
    """A short name for one set of pool settings (a different setting is a different pool)."""
    blob = json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in sorted(settings.items())})
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def collect_demos(episodes: int, first_seed: int = 0, max_steps: int = 300,
                  max_tries: int | None = None) -> list[dict]:
    """Successful scripted-expert episodes on Push-U: ``{"seed", "states" (T, 11), "actions" (T, 2)}``.

    Actions are the delta actions the environment executed, the expert planning on the Push-U scene.
    Start states that the expert does not solve within ``max_steps`` are skipped.
    """
    import gymnasium as gym

    import modo_sim  # noqa: F401  # registers the tasks
    from modo_sim.bench.fidelity import ExpertPolicy, to_delta
    from modo_sim.env import scene_path

    max_tries = max_tries or 3 * episodes
    pol = ExpertPolicy(0.0, scene_path(ENV_ID))
    env: Any = gym.make(ENV_ID, obs_mode="state", action_mode="delta").unwrapped
    demos: list[dict] = []
    try:
        for seed in range(first_seed, first_seed + max_tries):
            if len(demos) == episodes:
                break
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
            if solved:
                demos.append({"seed": seed, "states": np.array(states[:-1], np.float32),
                              "actions": np.array(actions, np.float32)})
    finally:
        env.close()
    if len(demos) < episodes:
        raise RuntimeError(f"the expert solved only {len(demos)} of {max_tries} start states from {first_seed}")
    return demos


def train_bc(demos: list[dict], epochs: tuple[int, ...], seed: int = 0, batch: int = 256,
             lr: float = 1e-3) -> dict[int, dict]:
    """Train one BC MLP and return its state dicts after each number of ``epochs`` (deterministic on CPU)."""
    import torch
    from torch import nn

    from modo_sim.policies.bc import MLPPolicy

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        x = torch.from_numpy(np.concatenate([d["states"] for d in demos]))
        y = torch.from_numpy(np.concatenate([d["actions"] for d in demos]))
        model = MLPPolicy(x.shape[1], y.shape[1])
        model.obs_mean.copy_(x.mean(0))
        model.obs_std.copy_(x.std(0).clamp_min(1e-3))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        snapshots: dict[int, dict] = {}
        for epoch in range(1, max(epochs) + 1):
            model.train()
            perm = torch.randperm(len(x), generator=g)
            for i in range(0, len(x), batch):
                idx = perm[i:i + batch]
                loss = nn.functional.mse_loss(model(x[idx]), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch in epochs:
                snapshots[epoch] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return snapshots
    finally:
        torch.set_num_threads(threads)


def checkpoint_name(epoch: int) -> str:
    return f"bc_pushu_ep{epoch}.pt"


def build_pool(out_dir: Path | str | None = None, verbose: bool = True, **overrides) -> list[Path]:
    """The track's BC checkpoints, made once per setting and then reused from ``out_dir``.

    ``overrides`` change :data:`DEFAULTS` (``episodes``, ``first_seed``, ``max_steps``, ``epochs``, ``seed``,
    ``batch``, ``lr``). Returns the checkpoint paths in order of training epochs.
    """
    import torch

    settings = {**DEFAULTS, **overrides}
    settings["epochs"] = tuple(sorted(int(e) for e in settings["epochs"]))
    folder = Path(out_dir or default_cache()) / settings_key(settings)
    paths = [folder / checkpoint_name(e) for e in settings["epochs"]]
    manifest = folder / "manifest.json"
    if manifest.exists() and all(p.exists() for p in paths):
        return paths

    def log(msg: str) -> None:
        if verbose:
            print(f"  pushu pool: {msg}", flush=True)

    log(f"collecting {settings['episodes']} scripted-expert demonstrations (once; cached in {folder})")
    demos = collect_demos(settings["episodes"], settings["first_seed"], settings["max_steps"])
    log(f"training behaviour cloning on {sum(len(d['actions']) for d in demos)} steps")
    snaps = train_bc(demos, settings["epochs"], settings["seed"], settings["batch"], settings["lr"])
    folder.mkdir(parents=True, exist_ok=True)
    for e, p in zip(settings["epochs"], paths):
        torch.save({"state_dict": snaps[e], "chunk": 1, "execute": 1, "env_id": ENV_ID, "epochs": e}, p)
    manifest.write_text(json.dumps({
        "env_id": ENV_ID, "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in settings.items()},
        "demo_seeds": [d["seed"] for d in demos], "demo_steps": int(sum(len(d["actions"]) for d in demos)),
        "checkpoints": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}, indent=1))
    return paths


def main() -> None:
    """Command line entry point: build (or find) the pool and print its checkpoint paths."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=None, help="Cache folder (default: ~/.cache/modo-sim/pushu_pool).")
    p.add_argument("--episodes", type=int, default=DEFAULTS["episodes"])
    p.add_argument("--epochs", type=int, nargs="+", default=list(DEFAULTS["epochs"]))
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    a = p.parse_args()
    for path in build_pool(a.out, episodes=a.episodes, epochs=tuple(a.epochs), seed=a.seed):
        print(path)


if __name__ == "__main__":
    main()
