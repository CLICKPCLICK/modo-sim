# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Rank the mixed-track Push-T policies with fitted Q evaluation (FQE) instead of a world model.

Off-policy evaluation baseline for the Fidelity Benchmark (issue #62). No simulator is used to score a policy:

1. Logged data: episodes of the two policies Modo's Push-T datasets are made of, random interaction and scripted
   expert demonstrations (``training/generate_dataset.py``), on training seeds, never on the benchmark's start
   states.
2. For each policy in the mixed pool, its action is computed at every logged next state (and at the benchmark's
   start states). Diffusion Policy gets the logged state history and its first action of the chunk; the expert
   plans from scratch at each state; noise (eps) is taken in expectation.
3. FQE fits Q(s, a) to (1 - gamma) * reward + gamma * Q(s', pi(s')) with the reward the T coverage after the step, then scores
   the policy by Q at the start states.
4. The ranking is compared with the physics ranking of the same policies on the same start states (a committed
   result file) with the benchmark's Spearman and MMRV.

The FQE estimate is a discounted mean coverage, the physics score is final coverage at the horizon, so only the
ranking is compared. Actions are 2-D delta actions as executed by the matched protocol.

Work is kept in <out>.partial.sqlite3. Without --resume an existing partial file
is refused. --max-minutes stops after completed work, keeps the file and exits 3.

    python benchmarks/fqe_baseline.py --out analysis_results/fqe_baseline_mixed.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402

import modo_sim  # noqa: E402,F401
from modo_sim.bench.checkpoint import (  # noqa: E402
    Checkpoint, StoppedEarly, add_resume_options, atomic_write, code_identity, file_identity,
)
from modo_sim.bench.fidelity import _git_commit, make_policy, to_delta  # noqa: E402
from modo_sim.bench.metrics import mmrv, spearman  # noqa: E402
from modo_sim.physics.mujoco_backend import MujocoBackend  # noqa: E402

DP_STEPS = (10000, 30000, 50000, 70000, 90000)
EXPERT_EPS = (0.0, 0.25, 0.5)
POOL = [f"dp_pusht_state_step{s}" for s in DP_STEPS] + [f"expert_eps{e:g}" for e in EXPERT_EPS] + ["random", "hold"]
REFERENCE = "push_t/fidelity_datamix_oracle.json"  # physics scores of this pool, 30 start states, horizon 150


# ----------------------------------------------------------------------------- logged data


def _state(obs) -> np.ndarray:
    return np.asarray(obs["state"] if isinstance(obs, dict) else obs, np.float32)


def collect(policy_spec: tuple, seeds: range, horizon: int, backend: MujocoBackend) -> list[dict]:
    """Episodes of one behaviour policy: states (T+1, 11), executed deltas (T, 2), coverage (T+1,)."""
    out = []
    for seed in seeds:
        pol = make_policy(policy_spec)
        env = gym.make("ModoPushT-v0", obs_mode="state", action_mode="delta").unwrapped
        obs, info = env.reset(seed=seed)
        pol.reset(seed)
        states, deltas, cov = [_state(obs)], [], [info["coverage"]]
        for _ in range(horizon):
            d = to_delta(pol(states), states[-1][:2], backend)
            obs, _, _, _, info = env.step(d)
            states.append(_state(obs))
            deltas.append(d)
            cov.append(info["coverage"])
        env.close()
        out.append({"states": np.array(states, np.float32), "deltas": np.array(deltas, np.float32),
                    "coverage": np.array(cov, np.float32)})
    return out


def start_states(first: int, n: int) -> np.ndarray:
    """The benchmark's start states (the state after ``reset(seed)``)."""
    env = gym.make("ModoPushT-v0", obs_mode="state").unwrapped
    s = np.array([_state(env.reset(seed=first + i)[0]) for i in range(n)], np.float32)
    env.close()
    return s


# ----------------------------------------------------------------------------- policy actions at given states


def dp_actions(path: str, histories: np.ndarray, seed: int, batch: int = 1024) -> np.ndarray:
    """First delta action of a Diffusion Policy chunk for each history (N, To, 11)."""
    pol = make_policy(("dp", path))
    backend, gen, out = MujocoBackend(), torch.Generator().manual_seed(seed), []
    for i in range(0, len(histories), batch):
        o = torch.from_numpy(histories[i:i + batch])
        out.append(pol.pol.act(o, pol.ddpm, 16, gen)[:, 0].numpy())
    pos = np.clip(np.concatenate(out), -1, 1)
    return np.array([to_delta(p, h[-1, :2], backend) for p, h in zip(pos, histories)], np.float32)


def expert_actions(states: np.ndarray, checkpoint: Checkpoint | None = None, phase: str = "expert") -> np.ndarray:
    """Noise-free expert delta at each state, planned from scratch (the plan is reset before every query)."""
    pol, backend = make_policy(("expert", 0.0)), MujocoBackend()
    pol.reset(0)
    out = []
    for i, s in enumerate(states):
        key = f"{phase}:{i}"
        saved = checkpoint.get_arrays(key) if checkpoint else None
        if saved is None:
            pol.expert.reset()
            action = to_delta(pol([s]), s[:2], backend)
            if checkpoint:
                checkpoint.put_arrays(key, action)
        else:
            action, = saved
        out.append(action)
    return np.array(out, np.float32)


def histories(episodes: list[dict], to: int, next_state: bool) -> np.ndarray:
    """State history of length ``to`` ending at each transition's state (or next state), padded at the start."""
    out = []
    for ep in episodes:
        S, T = ep["states"], len(ep["deltas"])
        for t in range(T):
            end = t + 1 if next_state else t
            idx = [max(0, k) for k in range(end - to + 1, end + 1)]
            out.append(S[idx])
    return np.array(out, np.float32)


def noise_deltas(states: np.ndarray, kind: str, k: int, rng: np.random.Generator,
                 backend: MujocoBackend) -> np.ndarray:
    """``k`` samples per state of a policy's random delta: (N, k, 2)."""
    n = len(states)
    if kind == "expert_noise":  # ExpertPolicy: a uniform random delta action
        return rng.uniform(-1, 1, (n, k, 2)).astype(np.float32)
    cur = states[:, None, :2] / backend.workspace_limit  # RandomPolicy: current position + U(-0.06, 0.06)
    pos = np.clip(cur + rng.uniform(-0.06, 0.06, (n, k, 2)), -1, 1)
    return np.clip((pos * backend.workspace_limit - states[:, None, :2]) / backend.action_scale, -1, 1).astype(
        np.float32)


# ----------------------------------------------------------------------------- FQE


class QNet(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray, width: int = 256, action_dim: int = 2) -> None:
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("std", torch.as_tensor(std))
        # Push-T: 11-D state and 2-D action; other data (benchmarks/trifinger_ope.py) set their own sizes
        self.net = nn.Sequential(nn.Linear(len(mean) + action_dim, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 1))

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([(s - self.mean) / self.std, a], -1)).squeeze(-1)


def policy_value(q: QNet, s: torch.Tensor, acts: dict) -> torch.Tensor:
    """E_a~pi Q(s, a) for a policy given as a mixture ``{"det": (N,2) or None, "noise": (N,k,2) or None, "eps"}``."""
    v = 0.0
    if acts["eps"] < 1.0:
        v = v + (1 - acts["eps"]) * q(s, acts["det"])
    if acts["eps"] > 0.0:
        n, k, _ = acts["noise"].shape
        qn = q(s[:, None].expand(n, k, s.shape[-1]).reshape(n * k, -1), acts["noise"].reshape(n * k, -1))
        v = v + acts["eps"] * qn.reshape(n, k).mean(1)
    return v


def fqe(data: dict, nxt: dict, start: tuple[torch.Tensor, dict], gamma: float, iters: int, steps: int,
        batch: int, seed: int, return_q: bool = False):
    """Fit Q for one policy; return its value at the start states as a discounted mean coverage.

    Q is fitted to the (1 - gamma)-scaled return, so its values stay in [0, 1] like coverage. With
    ``return_q`` the fitted network is returned too, as ``(value, q)`` (used by ``benchmarks/ope_baselines.py``)."""
    torch.manual_seed(seed)
    q = QNet(data["mean"], data["std"], action_dim=int(data["a"].shape[-1]))
    opt = torch.optim.Adam(q.parameters(), lr=3e-4)
    S, A, R, S2 = data["s"], data["a"], data["r"], data["s2"]
    n = len(S)
    for _ in range(iters):
        target_net = copy.deepcopy(q).eval()
        with torch.no_grad():
            # the scaled return of a coverage reward lies in [0, 1]; clipping keeps bootstrapping from diverging
            # on actions the logged data does not cover
            y = (1 - gamma) * R + gamma * policy_value(target_net, S2, nxt).clamp(0.0, 1.0)
        for _ in range(steps):
            idx = torch.randint(0, n, (batch,))
            loss = ((q(S[idx], A[idx]) - y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        value = float(policy_value(q, *start).clamp(0.0, 1.0).mean())
    return (value, q) if return_q else value


# ----------------------------------------------------------------------------- main


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--random-episodes", type=int, default=20)
    p.add_argument("--expert-episodes", type=int, default=20)
    p.add_argument("--horizon", type=int, default=150)
    p.add_argument("--first-seed", type=int, default=200_000, help="first benchmark start state")
    p.add_argument("--seeds", type=int, default=30, help="benchmark start states")
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--iters", type=int, default=100, help="target-network updates")
    p.add_argument("--steps", type=int, default=200, help="gradient steps per target update")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--noise-samples", type=int, default=8)
    p.add_argument("--fqe-seeds", type=int, default=3, help="FQE training seeds per policy")
    p.add_argument("--cache", type=Path, default=Path(".fqe_cache"))
    p.add_argument("--out", type=Path, default=Path("fqe_baseline.json"))
    add_resume_options(p)
    a = p.parse_args()
    deadline = time.monotonic() + 60*a.max_minutes if a.max_minutes is not None else None
    try:
        run(a, deadline)
    except StoppedEarly:
        Checkpoint(str(a.out) + ".partial.sqlite3").stop(a.max_minutes)


def run(a, deadline=None):
    ctx = prepare(a, deadline)
    finish(a, ctx)


def prepare(a, deadline=None, kind: str = "fqe") -> dict:
    """Steps 1 and 2: logged data, start states, the checkpoint and every pool policy's actions.

    Returns the pieces later steps need; ``benchmarks/ope_baselines.py`` reuses it with its own ``kind``."""
    from huggingface_hub import hf_hub_download

    from modo_sim.cli import KIT_REPO

    partial = Path(str(a.out) + ".partial.sqlite3")
    if partial.exists() and not a.resume:
        raise ValueError(f"Partial run exists at {partial}; use --resume or remove it to start over")
    a.cache.mkdir(parents=True, exist_ok=True)
    backend, t0 = MujocoBackend(), time.time()
    from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH
    import mujoco

    # The full caches are keyed by the inputs that generated them, too.
    identity = {"scene": file_identity(DEFAULT_SCENE_PATH), "modo": modo_sim.__version__,
                "mujoco": mujoco.__version__, "torch": torch.__version__, "numpy": np.__version__,
                "code": code_identity(), "commit": _git_commit()}
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)

    # 1. logged data (training seeds: random 1000.., expert 0..)
    data_file = a.cache / f"data_r{a.random_episodes}_e{a.expert_episodes}_h{a.horizon}_{cache_key}.npz"
    if not data_file.exists():
        eps = collect(("random",), range(1000, 1000 + a.random_episodes), a.horizon, backend)
        eps += collect(("expert", 0.0), range(0, a.expert_episodes), a.horizon, backend)
        buffer = io.BytesIO()
        np.savez(buffer, **{f"{k}_{i}": ep[k] for i, ep in enumerate(eps) for k in ep})
        atomic_write(data_file, buffer.getvalue())
    z = np.load(data_file)
    episodes = [{k: z[f"{k}_{i}"] for k in ("states", "deltas", "coverage")}
                for i in range(a.random_episodes + a.expert_episodes)]
    s = np.concatenate([ep["states"][:-1] for ep in episodes])
    s2 = np.concatenate([ep["states"][1:] for ep in episodes])
    log(f"logged data: {len(episodes)} episodes, {len(s)} transitions")
    from modo_sim.bench.splits import check_seed_range

    check_seed_range(a.first_seed, a.seeds)   # the locked test range is opened only through a logged --split test
    s0 = start_states(a.first_seed, a.seeds)

    paths = {f"dp_pusht_state_step{step}": hf_hub_download(KIT_REPO, f"policies/dp_pusht_state_step{step}.pt")
             for step in DP_STEPS}
    weights = {name: file_identity(path) for name, path in paths.items()}
    settings = {"kind": kind, **{k: v for k, v in vars(a).items()
                                if k not in ("resume", "out", "max_minutes", "workers")},
                "data": file_identity(data_file), "starts": hashlib.sha256(s0.tobytes()).hexdigest(),
                "pool": POOL, "weights": weights, "reference": file_identity(ROOT / "research" / "results" / REFERENCE),
                **identity}
    checkpoint = Checkpoint.start(a.out, settings, a.resume, deadline)
    action_key = hashlib.sha256(json.dumps(settings["data"], sort_keys=True).encode()).hexdigest()[:16]

    # 2. policy actions at next states and start states (cached)
    def cached(name: str, fn):
        action_identity = hashlib.sha256(json.dumps(weights.get(name), sort_keys=True).encode()).hexdigest()[:16]
        f = a.cache / f"{data_file.stem}_{name}_s{a.first_seed}x{a.seeds}_{action_key}_{action_identity}.npz"
        if not f.exists():
            nxt, st = fn()
            buffer = io.BytesIO()
            np.savez(buffer, nxt=nxt, st=st)
            atomic_write(f, buffer.getvalue())
            log(f"actions computed: {name}")
        g = np.load(f)
        return g["nxt"], g["st"]

    exp_nxt, exp_st = cached("expert", lambda: (expert_actions(s2, checkpoint, "next"),
                                               expert_actions(s0, checkpoint, "start")))
    rng = np.random.default_rng(0)
    acts = {}
    for step in DP_STEPS:
        name = f"dp_pusht_state_step{step}"
        path = paths[name]
        to = make_policy(("dp", path)).pol.To  # type: ignore[attr-defined]
        h0 = np.repeat(s0[:, None], to, 1)
        nxt, st = cached(name, lambda: (dp_actions(path, histories(episodes, to, True), 0),
                                        dp_actions(path, h0, 1)))
        acts[name] = ({"det": nxt, "noise": None, "eps": 0.0}, {"det": st, "noise": None, "eps": 0.0})
    for e in EXPERT_EPS:
        acts[f"expert_eps{e:g}"] = (
            {"det": exp_nxt, "noise": noise_deltas(s2, "expert_noise", a.noise_samples, rng, backend), "eps": e},
            {"det": exp_st, "noise": noise_deltas(s0, "expert_noise", a.noise_samples, rng, backend), "eps": e})
    acts["random"] = ({"det": None, "noise": noise_deltas(s2, "random", a.noise_samples, rng, backend), "eps": 1.0},
                      {"det": None, "noise": noise_deltas(s0, "random", a.noise_samples, rng, backend), "eps": 1.0})
    hold = np.array([to_delta(np.clip(x[:2] / 0.315, -1, 1), x[:2], backend) for x in np.concatenate([s2, s0])])
    acts["hold"] = ({"det": hold[:len(s2)], "noise": None, "eps": 0.0},
                    {"det": hold[len(s2):], "noise": None, "eps": 0.0})

    return {"episodes": episodes, "s": s, "s2": s2, "s0": s0, "acts": acts, "checkpoint": checkpoint,
            "paths": paths, "cached": cached, "log": log, "backend": backend, "t0": t0}


def finish(a, ctx: dict) -> None:
    """Steps 3 and 4: FQE per policy and the comparison with physics."""
    episodes, s, s2, s0, acts = ctx["episodes"], ctx["s"], ctx["s2"], ctx["s0"], ctx["acts"]
    checkpoint, log, t0 = ctx["checkpoint"], ctx["log"], ctx["t0"]

    # 3. FQE per policy
    def t(x):
        return None if x is None else torch.as_tensor(np.asarray(x, np.float32))

    data = {"s": t(s), "a": t(np.concatenate([ep["deltas"] for ep in episodes])), "s2": t(s2),
            "r": t(np.concatenate([ep["coverage"][1:] for ep in episodes])),
            "mean": s.mean(0), "std": s.std(0) + 1e-6}
    estimates: dict[str, list[float]] = {}
    for name in POOL:
        nxt, st = acts[name]
        nxt = {k: (t(v) if k != "eps" else v) for k, v in nxt.items()}
        st = {k: (t(v) if k != "eps" else v) for k, v in st.items()}
        estimates[name] = []
        for seed in range(a.fqe_seeds):
            key = f"estimate:{name}:{seed}"
            estimate = checkpoint.get_json(key)
            if estimate is None:
                estimate = fqe(data, nxt, (t(s0), st), a.gamma, a.iters, a.steps, a.batch, seed)
                checkpoint.put_json(key, estimate)
            estimates[name].append(estimate)
        log(f"{name:26s} FQE {np.mean(estimates[name]):.3f} ± {np.std(estimates[name]):.3f}")

    # 4. compare with physics
    ref = json.loads((ROOT / "research" / "results" / REFERENCE).read_text())
    gt = {r["policy"]: r["gt_final_coverage"] for r in ref["policies"]}
    g = np.array([gt[n] for n in POOL])
    per_seed = [np.array([estimates[n][k] for n in POOL]) for k in range(a.fqe_seeds)]
    mean_est = np.mean(per_seed, 0)
    report = {
        "setting": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items() if k not in ("resume", "max_minutes")},
        "logged_data": {"random_episodes": a.random_episodes, "expert_episodes": a.expert_episodes,
                        "transitions": int(len(s)), "seeds": "random 1000.., expert 0.. (training seeds)"},
        "physics_reference": f"research/results/{REFERENCE}",
        "policies": [{"policy": n, "physics_final_coverage": float(gt[n]),
                      "fqe_discounted_coverage": [float(x) for x in estimates[n]]} for n in POOL],
        "spearman_mean_estimate": float(spearman(g, mean_est)), "mmrv_mean_estimate": float(mmrv(g, mean_est)),
        "spearman_per_fqe_seed": [float(spearman(g, e)) for e in per_seed],
        "mmrv_per_fqe_seed": [float(mmrv(g, e)) for e in per_seed],
        "minutes": round((time.time() - t0) / 60, 1),
    }
    checkpoint.finish(a.out, report, newline=True)
    print(f"\n{'policy':26s} {'physics':>8s} {'FQE':>8s}")
    for n, x in zip(POOL, mean_est):
        print(f"{n:26s} {gt[n]:8.3f} {x:8.3f}")
    print(f"\nSpearman {report['spearman_mean_estimate']:.3f}  MMRV {report['mmrv_mean_estimate']:.3f}  "
          f"(per FQE seed: Spearman {[round(x, 3) for x in report['spearman_per_fqe_seed']]})")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
