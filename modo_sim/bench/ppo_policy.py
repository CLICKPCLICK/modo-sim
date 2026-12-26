# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""PPO policies (Stable-Baselines3) as a Fidelity Benchmark policy family (spec ``("ppo", path.zip)``).

A family trained by reinforcement learning, next to Diffusion Policy, behaviour cloning and the scripted planners.
``train_pool`` trains one PPO agent on a Modo task (state observations, delta actions, as ``training/train_ppo.py``)
and saves a snapshot after each budget of environment steps, for example 50k, 200k, 1M and 3M; the snapshots give
policies of graded quality. A stopped run resumes from its newest snapshot.

    python -m modo_sim.bench.ppo_policy --out runs/ppo --budgets 50000 200000 1000000 3000000
    python -m modo_sim.bench.fidelity --world-model oracle --ppo-policies runs/ppo/*.zip --expert-eps 0 0.5

In the benchmark a PPO policy acts deterministically (the mean action) on the newest 11-number state; its delta action
is turned into the position target it commands, as for behaviour cloning, so physics and the world model execute the
same move. Stable-Baselines3 is in the ``train`` extra.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np

from modo_sim.bench.policies import Policy, _file_sha256
from modo_sim.physics.mujoco_backend import MujocoBackend

DEFAULT_BUDGETS = (50_000, 200_000, 1_000_000, 3_000_000)


class PPOPolicy(Policy):
    """A Stable-Baselines3 PPO checkpoint (``MultiInputPolicy`` on ``{"state": 11 numbers}``) as a policy."""

    def __init__(self, path: str | Path) -> None:
        from stable_baselines3 import PPO

        path = Path(path)
        self.net = PPO.load(str(path), device="cpu").policy     # only the actor-critic network is kept
        self.net.set_training_mode(False)
        self.name = path.name.removesuffix(".zip")
        self._fingerprint = _file_sha256(path)
        self.b = MujocoBackend()
        self._dict_obs = hasattr(self.net.observation_space, "spaces")

    def reset(self, seed: int) -> None:
        """Deterministic actions: nothing to reset."""
        self.queue = []

    def act_delta(self, state: np.ndarray) -> np.ndarray:
        s = np.asarray(state, np.float32)
        obs = {"state": s} if self._dict_obs else s
        a, _ = self.net.predict(obs, deterministic=True)
        return np.clip(np.asarray(a, np.float64).reshape(2), -1, 1)

    def __call__(self, history):
        s = np.asarray(history[-1], np.float32)
        target = s[:2].astype(np.float64) + self.act_delta(s) * self.b.action_scale
        return np.clip(target / self.b.workspace_limit, -1, 1).astype(np.float32)


def snapshot_name(task: str, steps: int) -> str:
    return f"ppo_{task}_{steps}.zip"


def train_pool(out: str | Path, budgets=DEFAULT_BUDGETS, env_id: str = "ModoPushT-v0", n_envs: int = 8,
               seed: int = 0, log=print, **ppo_kwargs) -> list[Path]:
    """Train one PPO agent and save a snapshot at each budget (environment steps); resume from the newest one.

    ``ppo_kwargs`` override the PPO settings of ``training/train_ppo.py`` (``n_steps=512, batch_size=256``).
    Returns the snapshot paths in budget order.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    import modo_sim  # noqa: F401  # registers the tasks

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    task = env_id.removeprefix("Modo").removesuffix("-v0").lower()
    budgets = sorted(int(b) for b in budgets)
    paths = [out / snapshot_name(task, b) for b in budgets]
    done = [b for b, p in zip(budgets, paths) if p.exists()]
    if len(done) == len(budgets):
        return paths
    vec = make_vec_env(env_id, n_envs=n_envs, seed=seed, env_kwargs={"obs_mode": "state"})
    settings = {"n_steps": 512, "batch_size": 256, "gamma": 0.99, **ppo_kwargs}
    try:
        if done:
            model = PPO.load(str(out / snapshot_name(task, done[-1])), env=vec, device="cpu")
            log(f"resuming from {done[-1]:,} steps")
        else:
            model = PPO("MultiInputPolicy", vec, seed=seed, verbose=0, device="cpu", **settings)
        for b, p in zip(budgets, paths):
            if p.exists():
                continue
            todo = b - model.num_timesteps
            if todo > 0:
                model.learn(total_timesteps=todo, reset_num_timesteps=False, progress_bar=False)
            tmp = p.with_name(p.name + ".tmp.zip")
            model.save(str(tmp))
            tmp.replace(p)
            log(f"saved {p.name} after {model.num_timesteps:,} steps")
    finally:
        vec.close()
    return paths


def budget_of(path: str | Path) -> int:
    """Training steps encoded in a snapshot name (``ppo_<task>_<steps>.zip``)."""
    m = re.search(r"_(\d+)\.zip$", str(path))
    if not m:
        raise ValueError(f"not a PPO snapshot name: {path}")
    return int(m.group(1))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    for path in train_pool(a.out, a.budgets, a.env_id, a.n_envs, a.seed):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
