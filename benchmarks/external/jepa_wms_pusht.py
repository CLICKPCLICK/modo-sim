# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Policy-ranking fidelity of Meta's DINO-WM and JEPA-WM Push-T world models (facebookresearch/jepa-wms).

This track runs on the pymunk Push-T simulator those models were trained on, not on Modo's MuJoCo
tasks, so it scores outside world models in their own setting:

* Ground truth: each policy acts in the real pymunk env
the score is final goal coverage (and a dense
  pose cost: block distance to the goal in px + 60 x angle error in rad).
* World model: the same policy acts inside the world model. At every 5-step action chunk it sees the
  state that a pose read-out recovers from the predicted latent, picks the next chunk, and the model
  predicts the next latent. The world model's score for the policy is the read-out's final pose.
* Read-out oracle: the policy acts in the real env but sees the read-out of the *encoded real* frame.
  Its gap to ground truth is what the read-out alone costs
  the rest of the world model's gap is the
  world model's.
* Copier: a world model that never changes predicts each policy's start coverage, so it cannot rank.

The jepa-wms release has no state read-out for Push-T, so ``readout`` trains one (a small conv net on
the 16x16 DINOv2 patch grid) on random start states. jepa-wms is CC BY-NC 4.0: its code and weights are
downloaded from Meta's sources at run time and none of it is copied into Modo.

    git clone https://github.com/facebookresearch/jepa-wms
    pip install "pymunk<7" shapely gym pygame einops timm tensordict omegaconf ruamel.yaml clusterscope ...
    python benchmarks/external/jepa_wms_pusht.py readout --repo jepa-wms --model dino_wm_pusht --out ro.pt
    python benchmarks/external/jepa_wms_pusht.py track   --repo jepa-wms --model dino_wm_pusht --readout ro.pt
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

FS = 5                                   # env steps per world-model step (the models' frameskip)
GOAL = np.array([256.0, 256.0, np.pi / 4])
ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------------------------- setup
def prepare_repo(repo: str) -> None:
    """Drop the unpublished Push-T state head from the two Push-T configs, and make jepa-wms importable."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    for kind in ("dino-wm", "jepa-wm"):
        for cfg in (Path(repo) / "configs/evals/simu_env_planning/pt" / kind).glob("*.yaml"):
            s = cfg.read_text()
            s2 = re.sub(r"\n        state_head:\n          kind: vit\n(?:          .*\n)+", "\n", s, count=1)
            s2 = re.sub(r"        state_head: \$\{JEPAWM_LOGS\}.*\n", "", s2)
            s2 = s2.replace("      new_path_heads:\n        state_head: true\n", "      new_path_heads:\n")
            if s2 != s:
                cfg.write_text(s2)
    if repo not in sys.path:
        sys.path.insert(0, repo)


def load_model(repo: str, name: str):
    import torch
    import torch.hub as hub

    prepare_repo(repo)
    # The models fetch DINOv2 with torch.hub.load("facebookresearch/dinov2", ...); the notebook clones it into
    # the hub cache, and this skips torch.hub's GitHub API lookup, which some sandboxes block.
    if (Path(hub.get_dir()) / "facebookresearch_dinov2_main").exists():
        hub._parse_repo_info = lambda g: (*g.split("/"), "main")
    model, pre = torch.hub.load(repo, name, source="local", device="cpu")
    model.eval()
    return model, pre


def env_classes():
    from evals.simu_env_planning.envs.pusht_env.pusht_env import PushTEnv, pymunk_to_shapely

    class SimEnv(PushTEnv):
        """The same physics with rendering off, for lookahead and for ground-truth runs."""

        def _render_frame(self, mode):
            return None

    return PushTEnv, SimEnv, pymunk_to_shapely


def pose_cost(s):
    s = np.asarray(s)
    d = np.linalg.norm(s[..., 2:4] - GOAL[:2], axis=-1)
    a = np.abs(np.angle(np.exp(1j * (s[..., 4] - GOAL[2]))))
    return d + 60.0 * a


_COV = {}


def coverage_of_pose(x, y, angle):
    """Goal coverage of a T block at (x, y, angle), using the env's own block geometry."""
    _, SimEnv, to_shapely = env_classes() if "env" not in _COV else (None, None, _COV["shp"])
    if "env" not in _COV:
        env = SimEnv(with_velocity=True, render_size=64)
        env.seed(0)
        env.reset()
        _COV.update(env=env, shp=to_shapely)
    env, to_shapely = _COV["env"], _COV["shp"]
    # angle first: the block's centre of gravity is offset, so this order matches the env's own _set_state
    env.block.angle = float(angle)
    env.block.position = [float(x), float(y)]
    g = to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
    b = to_shapely(env.block, env.block.shapes)
    return g.intersection(b).area / g.area


# ------------------------------------------------------------------------------------------- policies
class Planner:
    """Cross-entropy planner with true-physics lookahead from the state it is given.

    With probability ``eps`` a chunk is replaced by random moves. Moves are relative, in units of 100 px.
    """

    def __init__(self, eps=0.0, samples=48, iters=2, horizon=3, seed=0):
        _, SimEnv, _ = env_classes()
        self.eps, self.samples, self.iters, self.H = eps, samples, iters, horizon
        self.rng = np.random.default_rng(seed)
        self.sim = SimEnv(with_velocity=True, render_size=64)
        self.sim.seed(0)
        self.sim.reset()
        self.mean = np.zeros((horizon, FS, 2))

    def reset(self):
        self.mean[:] = 0

    def _score(self, state, seqs):
        costs = np.empty(len(seqs))
        for i, seq in enumerate(seqs):
            self.sim._set_state(state)
            approach = 0.0
            for h in range(self.H):
                for k in range(FS):
                    self.sim.step(seq[h, k])
                s = self.sim._get_obs()
                approach += np.linalg.norm(s[0:2] - s[2:4])
            costs[i] = pose_cost(s) + 0.05 * approach
        return costs

    def __call__(self, state):
        if self.eps > 0 and self.rng.random() < self.eps:
            return self.rng.normal(0, 0.3, (FS, 2)).clip(-1, 1)
        state = np.asarray(state, dtype=np.float64)
        mean, std = np.roll(self.mean, -1, axis=0), np.full_like(self.mean, 0.4)
        mean[-1] = 0
        n_elite = max(4, self.samples // 8)
        for _ in range(self.iters):
            seqs = np.clip(mean + std * self.rng.normal(size=(self.samples, *mean.shape)), -1, 1)
            seqs[0] = np.clip(np.broadcast_to((state[2:4] - state[0:2]) / 100.0 / FS, mean.shape), -1, 1)
            elite = seqs[np.argsort(self._score(state, seqs))[:n_elite]]
            mean, std = elite.mean(0), elite.std(0) + 0.05
        self.mean = mean
        return mean[0]


class Chase:
    """Moves the pusher toward the block's centre: it bumps the block but never aims it."""

    def reset(self):
        pass

    def __call__(self, state):
        d = (np.asarray(state[2:4]) - np.asarray(state[0:2])) / 100.0 / FS
        return np.clip(np.broadcast_to(d, (FS, 2)), -1, 1).copy()


class Random:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def __call__(self, state):
        return self.rng.normal(0, 0.3, (FS, 2)).clip(-1, 1)


class Hold:
    def reset(self):
        pass

    def __call__(self, state):
        return np.zeros((FS, 2))


def policy_pool(samples):
    return {
        "planner_eps0": lambda i: Planner(0.0, samples, seed=i),
        "planner_eps0.25": lambda i: Planner(0.25, samples, seed=i),
        "planner_eps0.5": lambda i: Planner(0.5, samples, seed=i),
        "planner_eps0.75": lambda i: Planner(0.75, samples, seed=i),
        "chase": lambda i: Chase(),
        "random": lambda i: Random(i),
        "hold": lambda i: Hold(),
    }


# ------------------------------------------------------------------------------------------- read-out
def readout_net():
    import torch.nn as nn

    class Readout(nn.Module):
        """16x16x384 patch grid -> block x/512, y/512, cos, sin, agent x/512, y/512."""

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(384, 64, 1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
                nn.Conv2d(64, 32, 3, stride=2, padding=1), nn.GELU(), nn.Flatten(),
                nn.Linear(32 * 8 * 8, 256), nn.GELU(), nn.Linear(256, 6))

        def forward(self, z):
            sh = z.shape[:-4]
            x = z.reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)
            return self.net(x).reshape(*sh, 6)

    return Readout()


def readout_state(ro, z):
    """Latent (B, 1, 16, 16, 384) -> env state rows [ax, ay, bx, by, angle, 0, 0]."""
    import torch

    with torch.no_grad():
        y = ro(z).numpy()
    ang = np.arctan2(y[:, 3], y[:, 2]) % (2 * np.pi)
    zeros = np.zeros(len(y))
    return np.stack([y[:, 4] * 512, y[:, 5] * 512, y[:, 0] * 512, y[:, 1] * 512, ang, zeros, zeros], 1)


def encode_frames(model, frames, proprio, chunk=16):
    import torch

    out = []
    for i in range(0, len(frames), chunk):
        v = torch.tensor(np.asarray(frames[i:i + chunk])).permute(0, 3, 1, 2)[:, None].float()
        p = torch.tensor(np.asarray(proprio[i:i + chunk], dtype=np.float32))[:, None]
        with torch.no_grad():
            out.append(model.encode({"visual": v, "proprio": p})["visual"][:, 0])
    return torch.cat(out)


def collect_readout_data(n_episodes, T, seed):
    PushTEnv, _, _ = env_classes()
    rng = np.random.default_rng(seed)
    frames, props, states = [], [], []
    for e in range(n_episodes):
        env = PushTEnv(with_velocity=True, render_size=224)
        env.seed(seed * 100000 + e)
        obs, _ = env.reset()
        frames.append(obs["visual"])
        props.append(obs["proprio"])
        states.append(env._get_obs())
        for t in range(T):
            if rng.random() < 0.5:   # head for the block half the time, so pushes are in the data
                d = (np.array(env.block.position) - np.array(env.agent.position)) / 100.0
                act = np.clip(d / FS + rng.normal(0, 0.15, (FS, 2)), -1, 1)
            else:
                act = rng.normal(0, 0.3, (FS, 2)).clip(-1, 1)
            for k in range(FS):
                obs, *_ = env.step(act[k])
            frames.append(obs["visual"])
            props.append(obs["proprio"])
            states.append(env._get_obs())
    return np.stack(frames), np.stack(props), np.stack(states)


def train_readout(args):
    import torch

    torch.set_num_threads(os.cpu_count() or 2)
    model, _ = load_model(args.repo, args.model)
    t0 = time.time()
    F, P, S = collect_readout_data(args.episodes + args.test_episodes, args.length, seed=args.seed)
    Z = encode_frames(model, F, P)
    print(f"{len(F)} frames encoded in {time.time() - t0:.0f} s", flush=True)
    S = torch.tensor(S).float()
    Y = torch.stack([S[:, 2] / 512, S[:, 3] / 512, torch.cos(S[:, 4]), torch.sin(S[:, 4]),
                     S[:, 0] / 512, S[:, 1] / 512], -1)
    n_tr = args.episodes * (args.length + 1)
    ro = readout_net()
    opt = torch.optim.AdamW(ro.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    for ep in range(args.epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 128):
            idx = perm[i:i + 128]
            loss = ((ro(Z[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    ro.eval()
    with torch.no_grad():
        pred = ro(Z[n_tr:])
    tgt = Y[n_tr:]
    pos = ((pred[:, :2] - tgt[:, :2]) * 512).norm(dim=-1)
    ang = torch.rad2deg(torch.atan2(torch.sin(torch.atan2(pred[:, 3], pred[:, 2]) - torch.atan2(tgt[:, 3], tgt[:, 2])),
                                    torch.cos(torch.atan2(pred[:, 3], pred[:, 2]) - torch.atan2(tgt[:, 3], tgt[:, 2])))).abs()
    agent = ((pred[:, 4:] - tgt[:, 4:]) * 512).norm(dim=-1)
    report = {"model": args.model, "train_frames": n_tr, "test_frames": len(F) - n_tr,
              "block_px_median": float(pos.median()), "block_px_p90": float(pos.quantile(0.9)),
              "angle_deg_median": float(ang.median()), "angle_deg_p90": float(ang.quantile(0.9)),
              "agent_px_median": float(agent.median()), "seconds": round(time.time() - t0)}
    print(json.dumps(report, indent=2))
    torch.save(ro.state_dict(), args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------------------------- track
class Imagination:
    """Steps the world model one action chunk at a time, keeping only its context window."""

    def __init__(self, model, pre, frames, proprio):
        import torch

        self.m, self.pre = model, pre
        with torch.no_grad():
            z = model.encode({"visual": torch.tensor(frames).permute(0, 3, 1, 2)[:, None].float(),
                              "proprio": torch.tensor(np.asarray(proprio, dtype=np.float32))[:, None]})
        self.vid, self.prop, self.act = z["visual"], z["proprio"], None

    def step(self, actions):
        import torch

        with torch.no_grad():
            a = torch.tensor(np.asarray(actions)).float()
            a = self.pre.normalize_actions(a.reshape(-1, 2)).reshape(a.shape[0], 1, -1)
            af = self.m.model.encode_act(a)
            self.act = af if self.act is None else torch.cat([self.act, af], 1)
            K = self.m.ctxt_window
            pv, _, pp = self.m.model.forward_pred(self.vid[:, -K:], self.act[:, -K:], self.prop[:, -K:])
            self.vid = torch.cat([self.vid, pv[:, -1:]], 1)[:, -K:]
            self.prop = torch.cat([self.prop, pp[:, -1:]], 1)[:, -K:]
            self.act = self.act[:, -(K - 1):] if K > 1 else None
        return self.vid[:, -1]


def _true_episode(job):
    """(policy name, index, seed, steps, planner samples) -> final coverage, final pose cost, start coverage."""
    name, i, seed, steps, samples = job
    PushTEnv, SimEnv, _ = env_classes()
    env = SimEnv(with_velocity=True, render_size=64)
    env.seed(seed)
    env.reset()
    s0 = env._get_obs()
    pol = policy_pool(samples)[name](i)
    pol.reset()
    for _ in range(steps):
        a = pol(env._get_obs())
        for k in range(FS):
            env.step(a[k])
    s = env._get_obs()
    return coverage_of_pose(s[2], s[3], s[4]), float(pose_cost(s)), coverage_of_pose(s0[2], s0[3], s0[4])


def start_frames(seeds):
    PushTEnv, _, _ = env_classes()
    frames, props = [], []
    for seed in seeds:
        env = PushTEnv(with_velocity=True, render_size=224)
        env.seed(seed)
        obs, _ = env.reset()
        frames.append(obs["visual"])
        props.append(obs["proprio"])
    return np.stack(frames), np.stack(props)


def readout_oracle_episodes(model, ro, make, seeds, steps):
    """Real env, but the policy sees the read-out of the encoded real frame."""
    PushTEnv, _, _ = env_classes()
    envs, pols = [], []
    for i, seed in enumerate(seeds):
        env = PushTEnv(with_velocity=True, render_size=224)
        env.seed(seed)
        env.reset()
        envs.append(env)
        pols.append(make(i))
        pols[-1].reset()
    obs = [(e._render_frame("rgb_array"), e._get_obs()[[0, 1, 5, 6]]) for e in envs]
    for _ in range(steps):
        # velocities stay zero, as inside the world model, so only the read-out differs from ground truth
        st = readout_state(ro, encode_frames(model, [o[0] for o in obs], [o[1] for o in obs]))
        new = []
        for env, pol, s in zip(envs, pols, st):
            a = pol(s)
            for k in range(FS):
                o, *_ = env.step(a[k])
            new.append((o["visual"], o["proprio"]))
        obs = new
    out = []
    for env in envs:
        s = env._get_obs()
        out.append((coverage_of_pose(s[2], s[3], s[4]), float(pose_cost(s))))
    return out


def imagined_episodes(model, pre, ro, make, frames, props, steps, trace=False):
    im = Imagination(model, pre, frames, props)
    pols = [make(i) for i in range(len(frames))]
    for p in pols:
        p.reset()
    z = im.vid[:, -1]
    poses = [readout_state(ro, z)]
    for _ in range(steps):
        st = poses[-1]
        z = im.step(np.stack([p(s) for p, s in zip(pols, st)]))
        poses.append(readout_state(ro, z))
    final = [(coverage_of_pose(s[2], s[3], s[4]), float(pose_cost(s))) for s in poses[-1]]
    return final, (np.stack(poses) if trace else None)


def run_track(args):
    import multiprocessing as mp

    import torch

    sys.path.insert(0, str(ROOT))
    from modo_sim.bench.fidelity import mmrv, spearman

    torch.set_num_threads(os.cpu_count() or 2)
    model, pre = load_model(args.repo, args.model)
    ro = readout_net()
    ro.load_state_dict(torch.load(args.readout, weights_only=True))
    ro.eval()
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    frames, props = start_frames(seeds)
    pool = policy_pool(args.planner_samples)
    out_path = Path(args.out)
    rows, t0 = [], time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=prepare_repo, initargs=(args.repo,)) as procs:
        for name, make in pool.items():
            gt = np.array(procs.map(_true_episode, [(name, i, s, args.steps, args.planner_samples)
                                                    for i, s in enumerate(seeds)]))
            ora = np.array(readout_oracle_episodes(model, ro, make, seeds, args.steps)) if args.readout_oracle else None
            wm, trace = imagined_episodes(model, pre, ro, make, frames, props, args.steps, trace=(name == "hold"))
            wm = np.array(wm)
            row = {"policy": name,
                   "gt_final_coverage": float(gt[:, 0].mean()), "wm_final_coverage": float(wm[:, 0].mean()),
                   "gt_final_pose_cost": float(gt[:, 1].mean()), "wm_final_pose_cost": float(wm[:, 1].mean()),
                   "start_coverage": float(gt[:, 2].mean()),
                   "gt_per_seed": gt[:, :2].tolist(), "wm_per_seed": wm.tolist()}
            if ora is not None:
                row.update(readout_oracle_final_coverage=float(ora[:, 0].mean()),
                           readout_oracle_final_pose_cost=float(ora[:, 1].mean()), readout_oracle_per_seed=ora.tolist())
            if trace is not None:
                # hold never moves the block, so the read-out pose should stay at the start: this is drift
                d = np.linalg.norm(trace[:, :, 2:4] - trace[0:1, :, 2:4], axis=-1)
                row["hold_imagined_block_drift_px_median"] = np.median(d, axis=1).round(2).tolist()
            rows.append(row)
            msg = (f"{name:16s} cov GT {row['gt_final_coverage']:.3f} WM {row['wm_final_coverage']:.3f}"
                   + (f" RO {row['readout_oracle_final_coverage']:.3f}" if ora is not None else "")
                   + f" | cost GT {row['gt_final_pose_cost']:6.1f} WM {row['wm_final_pose_cost']:6.1f}"
                   + f"  ({time.time() - t0:.0f} s)")
            print(msg, flush=True)
            out_path.write_text(json.dumps({"partial": True, "policies": rows}, indent=2))

    def ranks(key):
        return np.array([r[key] for r in rows])

    gt, wm = ranks("gt_final_coverage"), ranks("wm_final_coverage")
    summary = {
        "world_model": args.model, "env": "pymunk Push-T from facebookresearch/jepa-wms", "readout": args.readout,
        "n_policies": len(rows), "seeds": args.seeds, "first_seed": args.first_seed, "env_steps": args.steps * FS,
        "planner_samples": args.planner_samples,
        "spearman": spearman(gt, wm), "mmrv": mmrv(gt, wm), "mean_abs_gap": float(np.abs(gt - wm).mean()),
        "spearman_pose_cost": spearman(-ranks("gt_final_pose_cost"), -ranks("wm_final_pose_cost")),
        "copier": "a world model that never changes predicts the start coverage for every policy, so it cannot rank them",
        "seconds": round(time.time() - t0),
    }
    if args.readout_oracle:
        ro_c = ranks("readout_oracle_final_coverage")
        summary.update(readout_oracle_spearman=spearman(gt, ro_c), readout_oracle_mmrv=mmrv(gt, ro_c),
                       readout_oracle_spearman_pose_cost=spearman(-ranks("gt_final_pose_cost"),
                                                                  -ranks("readout_oracle_final_pose_cost")))
    print(json.dumps(summary, indent=2))
    out_path.write_text(json.dumps({"summary": summary, "policies": rows}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("readout", help="Train the pose read-out for one model.")
    t = sub.add_parser("track", help="Score one model on the policy pool.")
    for p in (r, t):
        p.add_argument("--repo", default="jepa-wms", help="Path to a clone of facebookresearch/jepa-wms.")
        p.add_argument("--model", default="dino_wm_pusht", choices=["dino_wm_pusht", "jepa_wm_pusht"])
        p.add_argument("--out", required=True)
    r.add_argument("--episodes", type=int, default=1000)
    r.add_argument("--test-episodes", type=int, default=50)
    r.add_argument("--length", type=int, default=10, help="Action chunks per episode.")
    r.add_argument("--epochs", type=int, default=40)
    r.add_argument("--seed", type=int, default=1)
    t.add_argument("--readout", required=True)
    t.add_argument("--seeds", type=int, default=20)
    t.add_argument("--first-seed", type=int, default=500000)
    t.add_argument("--steps", type=int, default=30, help="Action chunks of 5 env steps (30 = 150 env steps).")
    t.add_argument("--planner-samples", type=int, default=48)
    t.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    t.add_argument("--readout-oracle", action="store_true", help="Also run the read-out oracle reference.")
    args = ap.parse_args()
    train_readout(args) if args.cmd == "readout" else run_track(args)


if __name__ == "__main__":
    main()
