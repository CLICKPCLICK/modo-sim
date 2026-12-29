# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A state world model of TriFinger cube pushing, learned from real (or simulated) episodes.

An ensemble of residual MLPs predicts, from the flat 97-D push observation and the 9 joint torques, the change
of the observation's *dynamic* fields over one 50 Hz step: cube position, orientation and corner keypoints,
joint positions, velocities and torques, fingertip positions, velocities and forces (79 values). The other
fields are not predicted but carried, so that a rollout always has a complete 97-D observation: the goal, robot
id, camera delay and confidence stay as they were, ``action`` becomes the torque just applied and the achieved
goal is set to the predicted cube position. Each member trains on its own bootstrap sample with the mean squared
error of normalised changes; rollouts use the members' mean.

    python training/train_trifinger_dynamics.py --records records/trifinger_push_real_expert --out runs/tf_wm

Training saves a resume file every ``save_every`` steps and continues from it when run again with the same
settings, so an interrupted run ends with the same weights as an uninterrupted one. Episodes are split into
training and validation by episode, never by transition. :func:`evaluate` rolls the model open loop from
start points of held-out episodes with the logged torques and reports the cube position error after 1, 10 and
50 steps in centimetres, next to a cube that does not move.

The real cube pose comes from cameras at 10 Hz with a delay, so in real data it changes only every few control
steps; the 1-step error mostly measures that hold, and the 10 and 50-step errors are the informative ones.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from modo_sim.real.records import RealEpisode
from modo_sim.real.trifinger import ACTION_DIM, OBS_DIM, PUSH_SLICES, SUCCESS_DISTANCE_M

DYNAMIC_FIELDS = (
    "camera_observation/object_position", "camera_observation/object_orientation",
    "camera_observation/object_keypoints",
    "robot_observation/position", "robot_observation/velocity", "robot_observation/torque",
    "robot_observation/fingertip_position", "robot_observation/fingertip_velocity",
    "robot_observation/fingertip_force",
)
DYN_IDX = np.concatenate([np.arange(PUSH_SLICES[f][0].start, PUSH_SLICES[f][0].stop) for f in DYNAMIC_FIELDS])
CUBE = PUSH_SLICES["camera_observation/object_position"][0]
ACHIEVED = PUSH_SLICES["achieved_goal/object_position"][0]
LAST_ACTION = PUSH_SLICES["action"][0]
QUAT = PUSH_SLICES["camera_observation/object_orientation"][0]
HORIZONS = (1, 10, 50)
MODEL_FILE = "model.pt"
RESUME_FILE = "resume.pt"
HISTORY_FILE = "history.json"


@dataclass(frozen=True)
class Config:
    members: int = 5
    hidden: int = 256
    blocks: int = 2
    steps: int = 2000
    batch: int = 256
    lr: float = 1e-3
    val_fraction: float = 0.2
    seed: int = 0
    save_every: int = 200


def _torch():
    import torch
    from torch import nn
    return torch, nn


def build_ensemble(members: int, hidden: int, blocks: int, d_in: int = OBS_DIM + ACTION_DIM,
                   d_out: int = len(DYN_IDX)):
    """``members`` residual MLPs evaluated in parallel: (E, B, d_in) -> (E, B, d_out)."""
    import torch
    from torch import nn

    class Ensemble(nn.Module):
        def __init__(self) -> None:
            super().__init__()

            def lin(i: int, o: int, zero: bool = False):
                w = torch.empty(members, i, o)
                for e in range(members):
                    nn.init.kaiming_uniform_(w[e].T, a=5 ** 0.5)
                if zero:
                    w.zero_()
                return nn.Parameter(w), nn.Parameter(torch.zeros(members, 1, o))

            self.w_in, self.b_in = lin(d_in, hidden)
            self.blocks = nn.ParameterList()
            for _ in range(blocks):
                w1, b1 = lin(hidden, hidden)
                w2, b2 = lin(hidden, hidden, zero=True)     # each block starts as the identity
                self.blocks.extend([w1, b1, w2, b2])
            self.w_out, self.b_out = lin(hidden, d_out)

        def forward(self, x):
            act = nn.functional.silu
            h = act(torch.baddbmm(self.b_in, x, self.w_in))
            p = list(self.blocks)
            for k in range(0, len(p), 4):
                h = h + torch.baddbmm(p[k + 3], act(torch.baddbmm(p[k + 1], h, p[k])), p[k + 2])
            return torch.baddbmm(self.b_out, act(h), self.w_out)

    return Ensemble()


# ------------------------------------------------------------------------------------------------ data
def split_episodes(episodes: Sequence[RealEpisode], val_fraction: float, seed: int
                   ) -> tuple[list[RealEpisode], list[RealEpisode]]:
    """Training and validation episodes, split by episode with a seeded permutation (at least one of each)."""
    if len(episodes) < 2:
        raise ValueError("need at least two episodes to split into training and validation")
    order = np.random.default_rng(seed).permutation(len(episodes))
    n_val = min(len(episodes) - 1, max(1, int(round(val_fraction * len(episodes)))))
    val = sorted(int(i) for i in order[:n_val])
    train = sorted(int(i) for i in order[n_val:])
    return [episodes[i] for i in train], [episodes[i] for i in val]


def transitions(episodes: Iterable[RealEpisode]) -> tuple[np.ndarray, np.ndarray]:
    """Inputs (observation, torque) ``(N, 106)`` and targets (change of the dynamic fields) ``(N, 79)``."""
    X, Y = [], []
    for e in episodes:
        o = np.asarray(e.observations["obs"], np.float32)
        a = np.asarray(e.actions, np.float32)
        if len(o) < 2:
            continue
        X.append(np.concatenate([o[:-1], a[:-1]], 1))
        Y.append(o[1:, DYN_IDX] - o[:-1, DYN_IDX])
    if not X:
        raise ValueError("no episode has two or more steps")
    return np.concatenate(X), np.concatenate(Y)


# ------------------------------------------------------------------------------------------------ model
class TriFingerDynamics:
    """A trained ensemble with its normalisation; ``step`` advances flat observations by one control step."""

    def __init__(self, model: Any, stats: dict[str, np.ndarray]) -> None:
        self.model = model.eval()
        self.stats = {k: np.asarray(v, np.float32) for k, v in stats.items()}

    @classmethod
    def load(cls, path: str | Path) -> TriFingerDynamics:
        from modo_sim.checkpoints import load_checkpoint

        ck = load_checkpoint(path)
        cfg = Config(**ck["config"])
        model = build_ensemble(cfg.members, cfg.hidden, cfg.blocks)
        model.load_state_dict(ck["state_dict"])
        return cls(model, {k: np.asarray(ck[k]) for k in ("x_mu", "x_sd", "y_mu", "y_sd")})

    def step(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Next observations ``(B, 97)`` from observations ``(B, 97)`` and torques ``(B, 9)``."""
        torch, _ = _torch()
        obs = np.asarray(obs, np.float32)
        action = np.asarray(action, np.float32)
        s = self.stats
        x = (np.concatenate([obs, action], 1) - s["x_mu"]) / s["x_sd"]
        with torch.no_grad():
            dn = self.model(torch.from_numpy(x)[None].expand(self.model.w_in.shape[0], -1, -1)).mean(0).numpy()
        nxt = obs.copy()
        nxt[:, DYN_IDX] += dn * s["y_sd"] + s["y_mu"]
        q = nxt[:, QUAT]
        nxt[:, QUAT] = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
        nxt[:, ACHIEVED] = nxt[:, CUBE]
        nxt[:, LAST_ACTION] = action
        return nxt

    def rollout(self, obs0: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Open-loop observations after each of ``actions`` ``(B, H, 9)`` from ``obs0`` ``(B, 97)``: ``(B, H, 97)``."""
        out, o = [], np.asarray(obs0, np.float32)
        for t in range(actions.shape[1]):
            o = self.step(o, actions[:, t])
            out.append(o)
        return np.stack(out, 1)


# ------------------------------------------------------------------------------------------------ training
def _resume_matches(state: dict, cfg: Config, data_id: str) -> bool:
    return state.get("config") == asdict(cfg) and state.get("data_id") == data_id


def _data_id(train_eps: Sequence[RealEpisode]) -> str:
    import hashlib

    h = hashlib.sha256()
    for e in train_eps:
        h.update(e.episode_id.encode())
        h.update(np.ascontiguousarray(e.observations["obs"], np.float32).tobytes())
        h.update(np.ascontiguousarray(e.actions, np.float32).tobytes())
    return h.hexdigest()


def train(episodes: Sequence[RealEpisode], out: str | Path, cfg: Config = Config(), stop_after: int | None = None,
          log=print) -> dict:
    """Train on the training split of ``episodes`` and write ``out/model.pt`` (plus ``resume.pt`` on the way).

    If ``out/resume.pt`` exists from a run with the same config and training data, training continues from it.
    ``stop_after`` ends the call after that many steps in total (for tests and time-limited sessions); the
    resume file is then kept and no model is written. Returns ``{"step", "done", "train_episodes",
    "val_episodes", "losses"}``.
    """
    torch, _ = _torch()
    from modo_sim.checkpoints import load_resume_state, save_checkpoint

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = split_episodes(episodes, cfg.val_fraction, cfg.seed)
    X, Y = transitions(tr)
    x_mu, x_sd = X.mean(0), X.std(0) + 1e-6
    y_mu, y_sd = Y.mean(0), Y.std(0) + 1e-6
    Xn = torch.as_tensor((X - x_mu) / x_sd)
    Yn = torch.as_tensor((Y - y_mu) / y_sd)
    data_id = _data_id(tr)

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    boot = np.stack([rng.integers(0, len(X), len(X)) for _ in range(cfg.members)])
    model = build_ensemble(cfg.members, cfg.hidden, cfg.blocks)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    step, losses = 0, []
    resume = out / RESUME_FILE
    if resume.exists():
        state = load_resume_state(resume)
        if not _resume_matches(state, cfg, data_id):
            raise ValueError(f"{resume} is from another config or other training data; use a new --out")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        step, losses = int(state["step"]), list(state["losses"])
        log(f"resumed at step {step}/{cfg.steps}")

    def save_resume() -> None:
        tmp = resume.with_suffix(".tmp")
        torch.save({"config": asdict(cfg), "data_id": data_id, "model": model.state_dict(),
                    "opt": opt.state_dict(), "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "step": step, "losses": losses}, tmp)
        tmp.replace(resume)

    end = cfg.steps if stop_after is None else min(cfg.steps, stop_after)
    model.train()
    while step < end:
        cols = rng.integers(0, boot.shape[1], (cfg.members, cfg.batch))
        idx = torch.as_tensor(np.take_along_axis(boot, cols, 1))
        loss = ((model(Xn[idx]) - Yn[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        losses.append(float(loss.detach()))
        if step % cfg.save_every == 0 or step == end:
            save_resume()
        if step % max(1, cfg.steps // 10) == 0:
            log(f"step {step}/{cfg.steps} mse {np.mean(losses[-50:]):.4f}")
    info = {"step": step, "done": step >= cfg.steps, "train_episodes": [e.episode_id for e in tr],
            "val_episodes": [e.episode_id for e in va], "losses": losses}
    if step >= cfg.steps:
        save_checkpoint({"state_dict": model.state_dict(), "config": asdict(cfg), "x_mu": x_mu, "x_sd": x_sd,
                         "y_mu": y_mu, "y_sd": y_sd, "data_id": data_id}, out / MODEL_FILE)
        (out / HISTORY_FILE).write_text(json.dumps({k: v for k, v in info.items()}, indent=1))
    return info


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate(model: TriFingerDynamics, episodes: Sequence[RealEpisode], horizons: Sequence[int] = HORIZONS,
             stride: int = 50, max_starts: int | None = None) -> dict:
    """Cube position error (cm) of open-loop rollouts from start points every ``stride`` steps of ``episodes``.

    For each horizon H the start points are those with H logged steps after them. Reports median and mean error
    and the same for a cube that stays where it was at the start (``still``), and the cube's orientation error
    (``cube_deg_*``, the angle between predicted and logged orientation).
    """
    out: dict[str, Any] = {"episodes": len(episodes), "stride": stride}
    hmax = max(horizons)
    starts, obs0, acts, truth = [], [], [], []
    for e in episodes:
        o, a = np.asarray(e.observations["obs"], np.float32), np.asarray(e.actions, np.float32)
        for t in range(0, len(o) - 1, stride):
            starts.append((e.episode_id, t))
            obs0.append(o[t])
            h = min(hmax, len(o) - 1 - t)
            pad = hmax - h
            acts.append(np.pad(a[t:t + h], ((0, pad), (0, 0))))
            truth.append(np.pad(o[t + 1:t + 1 + h][:, np.r_[CUBE, QUAT]], ((0, pad), (0, 0)), constant_values=np.nan))
    if max_starts is not None:
        starts, obs0, acts, truth = starts[:max_starts], obs0[:max_starts], acts[:max_starts], truth[:max_starts]
    if not starts:
        raise ValueError("no start points")
    rolled = model.rollout(np.stack(obs0), np.stack(acts))
    pred, pred_q = rolled[:, :, CUBE], rolled[:, :, QUAT]
    TQ = np.stack(truth)
    T, Tq = TQ[:, :, :3], TQ[:, :, 3:]
    still = np.stack(obs0)[:, None, CUBE]
    for H in horizons:
        ok = np.isfinite(T[:, H - 1, 0])
        err = np.linalg.norm(pred[ok, H - 1] - T[ok, H - 1], axis=1) * 100
        err0 = np.linalg.norm(still[ok, 0] - T[ok, H - 1], axis=1) * 100
        out[f"H{H}"] = {"n": int(ok.sum()),
                        "cube_cm_median": float(np.median(err)) if ok.any() else None,
                        "cube_cm_mean": float(err.mean()) if ok.any() else None,
                        "still_cm_median": float(np.median(err0)) if ok.any() else None,
                        "still_cm_mean": float(err0.mean()) if ok.any() else None}
        deg = quaternion_angle_deg(pred_q[ok, H - 1], Tq[ok, H - 1])
        out[f"H{H}"].update({"cube_deg_median": float(np.median(deg)) if ok.any() else None,
                             "cube_deg_mean": float(deg.mean()) if ok.any() else None})
    return out


def quaternion_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Rotation angle (degrees) between unit quaternions ``(..., 4)``; ``q`` and ``-q`` are the same rotation."""
    a = np.asarray(q1, np.float64)
    b = np.asarray(q2, np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    d = np.clip(np.abs(np.sum(a * b, axis=-1)), 0.0, 1.0)
    return np.degrees(2 * np.arccos(d))


GOAL = PUSH_SLICES["desired_goal/object_position"][0]


def outcome_agreement(model: TriFingerDynamics, episodes: Sequence[RealEpisode],
                      success_distance: float = SUCCESS_DISTANCE_M) -> dict:
    """Whole-episode open-loop rollouts with the logged torques: does the model predict the logged outcome?

    The predicted outcome is whether the cube ends within ``success_distance`` of the goal (the push task's rule);
    the logged one is the record's ``success``. Returns per-episode rows and the agreement over episodes with a
    logged outcome.
    """
    rows = []
    for e in episodes:
        o, a = np.asarray(e.observations["obs"], np.float32), np.asarray(e.actions, np.float32)
        n = min(len(o), len(a) + 1)
        if n < 2:
            continue
        final = model.rollout(o[:1], a[None, :n - 1])[0, -1]
        dist = float(np.linalg.norm(final[CUBE] - o[0, GOAL]))
        logged = None if e.success is None else bool(e.success)
        rows.append({"episode_id": e.episode_id, "logged_success": logged, "predicted_success": bool(dist < success_distance),
                     "predicted_goal_distance_m": dist,
                     "logged_goal_distance_m": float(np.linalg.norm(o[n - 1, CUBE] - o[0, GOAL]))})
    known = [r for r in rows if r["logged_success"] is not None]
    agree = [r["logged_success"] == r["predicted_success"] for r in known]
    return {"episodes": rows, "n": len(known), "agreement": float(np.mean(agree)) if agree else None,
            "logged_success_rate": float(np.mean([r["logged_success"] for r in known])) if known else None,
            "predicted_success_rate": float(np.mean([r["predicted_success"] for r in known])) if known else None}
