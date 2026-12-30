# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""LeRobot policies as a benchmark policy family: spec ``("lerobot", source[, convention])`` (issue #165).

``source`` is a Hugging Face Hub repo id (``lerobot/diffusion_pusht``), a local folder saved with
``save_pretrained``, or an already built LeRobot policy object (tests). The adapter turns the benchmark's
11-D state history into the observation keys the policy declares in its config, and the policy's action back
into a Modo position action in [-1, 1]:

* ``observation.state``: the pusher position;
* ``observation.environment_state``: the full 11-D Modo state;
* ``observation.image`` (or any image key): a ``top_cam`` frame rendered from the current state with the
  policy's own MuJoCo copy, resized to the shape in the config. Inside imagination this is the world model's
  state, so the policy sees what the model believes.

``convention`` says how positions are expressed:

* ``"modo"`` (default): metres for observations and the normalised position target for actions, as in the
  Modo LeRobot datasets (``scripts/export_lerobot.py``) and the LeRobot env wrapper;
* ``"gym_pusht"``: LeRobot's own PushT (gym-pusht) pixel frame, 0 to 512 with y pointing down, mapped
  linearly onto Modo's workspace. The tasks differ in physics and scale, so a gym-pusht policy is a
  cross-simulator policy here.

Action chunks: LeRobot keeps its own observation and action queues inside ``select_action``. ``reset(seed)``
clears them and seeds the sampling noise from the episode seed, so a rollout is reproducible and batched and
single rollouts agree. The preprocessor and postprocessor saved with a pretrained policy (normalisation) are
applied when present.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from modo_sim.bench.policies import Policy

PUSHT_PX = 512.0   # gym-pusht workspace side in pixels


def _identity(x):
    return x


class LeRobotPolicy(Policy):
    """A LeRobot ``PreTrainedPolicy`` acting through the benchmark's policy interface."""

    def __init__(self, source: Any, convention: str = "modo", xml_path: str | Path | None = None,
                 device: str = "cpu") -> None:
        if convention not in ("modo", "gym_pusht"):
            raise ValueError(f"convention must be 'modo' or 'gym_pusht', got {convention!r}")
        self.convention, self.device = convention, device
        self.pre, self.post = _identity, _identity
        if isinstance(source, (str, Path)):
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.factory import get_policy_class, make_pre_post_processors

            cfg = PreTrainedConfig.from_pretrained(str(source))
            self.policy = get_policy_class(cfg.type).from_pretrained(str(source))
            try:
                self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=str(source))
            except Exception:  # noqa: BLE001  older checkpoints carry normalisation inside the model
                pass
            self.name = "lerobot_" + str(source).rstrip("/").split("/")[-1]
            self._fingerprint = f"lerobot:{source}:{convention}"
        else:
            self.policy = source
            self.name = "lerobot_" + type(source).__name__
            self._fingerprint = f"lerobot-object:{id(source)}:{convention}"
        self.policy.to(device).eval()
        cfg = self.policy.config
        self.inputs = dict(cfg.input_features)
        self.action_dim = int(cfg.output_features["action"].shape[0])
        if self.action_dim != 2:
            raise ValueError(f"the pushing tasks need a 2-D action, the policy outputs {self.action_dim}")
        self.image_keys = [k for k, f in self.inputs.items() if "image" in k]
        self._backend = None
        if self.image_keys:
            from modo_sim.physics.mujoco_backend import MujocoBackend

            self._backend = MujocoBackend(xml_path=xml_path)
        from modo_sim.physics.mujoco_backend import WORKSPACE_LIMIT

        self.limit = float(WORKSPACE_LIMIT)   # workspace half-width (m), mapped onto gym-pusht's 0..512 pixels
        self.gen = torch.Generator().manual_seed(0)

    # -- conversions --------------------------------------------------------
    def _pos_to_policy(self, xy: np.ndarray) -> np.ndarray:
        if self.convention == "modo":
            return np.asarray(xy, np.float32)
        u = (np.asarray(xy, np.float64) / self.limit + 1.0) / 2.0
        return np.array([u[0] * PUSHT_PX, (1.0 - u[1]) * PUSHT_PX], np.float32)

    def _action_to_modo(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, np.float64).reshape(-1)[:2]
        if self.convention == "gym_pusht":
            a = np.array([a[0] / PUSHT_PX * 2.0 - 1.0, 1.0 - a[1] / PUSHT_PX * 2.0])
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def _render(self, state: np.ndarray, shape) -> torch.Tensor:
        import mujoco

        b = self._backend
        assert b is not None
        q = b._qpos_idx
        b.data.qpos[q["pusher_x"]], b.data.qpos[q["pusher_y"]] = float(state[0]), float(state[1])
        b.data.qpos[q["t_x"]], b.data.qpos[q["t_y"]] = float(state[4]), float(state[5])
        b.data.qpos[q["t_yaw"]] = float(np.arctan2(state[7], state[6]))
        mujoco.mj_forward(b.model, b.data)
        c, h, w = (shape if shape[0] == 3 else (shape[2], shape[0], shape[1]))
        rgb = b.render_rgb(width=int(w), height=int(h), camera="top_cam")
        return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0)

    def observation(self, state: np.ndarray) -> dict[str, torch.Tensor]:
        """The policy's input batch (batch size 1) for one 11-D state."""
        batch: dict[str, torch.Tensor] = {}
        for key, feat in self.inputs.items():
            if key in self.image_keys:
                batch[key] = self._render(state, tuple(feat.shape))[None]
            elif key.endswith("environment_state"):
                batch[key] = torch.from_numpy(np.asarray(state, np.float32)[: feat.shape[0]])[None]
            elif key.endswith("state"):
                batch[key] = torch.from_numpy(self._pos_to_policy(state[:2]))[None]
        return {k: v.to(self.device) for k, v in batch.items()}

    # -- Policy interface ----------------------------------------------------
    def reset(self, seed: int) -> None:
        """Clear LeRobot's observation and action queues and seed the diffusion noise for this episode."""
        self.policy.reset()
        self.gen = torch.Generator().manual_seed(int(seed))

    @torch.no_grad()
    def __call__(self, history: list[np.ndarray]) -> np.ndarray:
        batch = self.pre(self.observation(history[-1]))
        # Sampling (initial noise and every DDPM step) draws from torch's global generator. Run it on a forked
        # generator seeded from this episode's stream: reproducible, independent of other policies, and the
        # global state is left untouched.
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self.gen))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            action = self.policy.select_action(batch)
        action = self.post(action)
        return self._action_to_modo(action.detach().cpu().numpy())

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()


__all__ = ["LeRobotPolicy", "PUSHT_PX"]
