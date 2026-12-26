# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Record human demonstrations by moving the pusher with the keyboard or the mouse.

    python examples/teleop.py --out data/teleop --first-seed 500000 --episodes 20
    python examples/teleop.py --out data/teleop --env-id ModoPushL-v0

A window (matplotlib) shows the overhead camera, enlarged. The episode runs at 25 steps per second (the simulation
still advances 20 ms per step) and only while you give input, so you can take your time.

Controls:

* Arrow keys or W A S D: move the pusher (a full delta action, 2 cm per step); hold Shift for half speed.
* Mouse: hold the left button and the pusher follows the cursor (at most 2 cm per step).
* Enter: save the episode and start the next one. An episode that reaches success, or ``--max-steps``, is saved
  and the next one starts by itself.
* Backspace: discard the episode and restart it from the same start state.
* Escape or closing the window: stop (the current episode is saved if it has steps; pass ``--discard-unfinished``
  to drop it).

Episodes are saved in the standard dataset format of ``modo_sim.data`` (``out/chunk_XXX/episode_XXXXXX.npz``, keys
``rgb``, ``state``, ``action``, ``reward``, ``coverage``, ``success``, ``seed``, plus ``source = "teleop"``), so
``modo_sim.data.load_episode`` and every training script read them. Start seeds come from ``--first-seed`` on; pick
seeds that do not overlap the benchmark's dev (200000+) or test (900000+) start states. At the end
``manifest.json`` is written for the folder.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np

import modo_sim  # noqa: F401  # registers the tasks
from modo_sim.data import episode_path, write_manifest

CAMERA_HEIGHT = 0.92          # top_cam height above the table (m)
CAMERA_FOVY_DEG = 45.0
PUSHER_HEIGHT = 0.022         # the pusher's centre above the table (m)
KEY_DIRS = {"up": (0, 1), "w": (0, 1), "down": (0, -1), "s": (0, -1), "left": (-1, 0), "a": (-1, 0),
            "right": (1, 0), "d": (1, 0)}


def keys_to_action(pressed: set[str]) -> np.ndarray | None:
    """Delta action for the held keys (None when no movement key is held). Shift halves the speed."""
    v = np.zeros(2)
    for k in pressed:
        v += KEY_DIRS.get(k.lower().replace("shift+", ""), (0, 0))
    if not v.any():
        return None
    v = v / np.linalg.norm(v)
    if any(k.startswith("shift") for k in pressed):
        v *= 0.5
    return v.astype(np.float32)


def pixel_to_world(u: float, v: float, size: int) -> np.ndarray:
    """Image pixel (column u, row v) of the overhead camera -> table point (x, y) at the pusher's height (m)."""
    half = (CAMERA_HEIGHT - PUSHER_HEIGHT) * np.tan(np.radians(CAMERA_FOVY_DEG / 2))
    c = (size - 1) / 2
    return np.array([(u - c) / (size / 2) * half, -(v - c) / (size / 2) * half])


def mouse_to_action(target_xy: np.ndarray, pusher_xy: np.ndarray, action_scale: float = 0.02) -> np.ndarray:
    """Delta action that moves the pusher towards ``target_xy`` by at most one step."""
    return np.clip((np.asarray(target_xy) - np.asarray(pusher_xy)) / action_scale, -1, 1).astype(np.float32)


class TeleopRecorder:
    """Runs one environment, records the steps a human commands and saves them as dataset episodes."""

    def __init__(self, out_dir: str | Path, env_id: str = "ModoPushT-v0", max_steps: int = 300,
                 first_seed: int = 500_000, **env_kwargs) -> None:
        self.out_dir = Path(out_dir)
        self.env_id = env_id
        self.max_steps = int(max_steps)
        self.env = gym.make(env_id, obs_mode="rgb_state", **env_kwargs).unwrapped
        self.seed = int(first_seed)
        self.saved: list[Path] = []
        self.start(self.seed)

    def start(self, seed: int) -> None:
        """Begin (or restart) the episode from start state ``seed``."""
        self.seed = int(seed)
        self.obs, info = self.env.reset(seed=self.seed)
        self.rgb, self.state = [self.obs["rgb"]], [self.obs["state"]]
        self.actions: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.coverage: list[float] = []
        self.success = bool(info["is_success"])

    @property
    def pusher_xy(self) -> np.ndarray:
        return np.asarray(self.obs["state"][:2], np.float64)

    def step(self, action: np.ndarray) -> bool:
        """Apply one delta action and record it. Returns True when the episode is over (success or step limit)."""
        a = np.clip(np.asarray(action, np.float32).reshape(2), -1, 1)
        self.obs, r, terminated, _, info = self.env.step(a)
        self.rgb.append(self.obs["rgb"])
        self.state.append(self.obs["state"])
        self.actions.append(a)
        self.rewards.append(float(r))
        self.coverage.append(float(info["coverage"]))
        self.success = bool(info["is_success"])
        return bool(terminated) or len(self.actions) >= self.max_steps

    def episode(self) -> dict[str, np.ndarray]:
        """The recorded episode in the format of ``modo_sim.data.collect_episode``."""
        return {"rgb": np.stack(self.rgb).astype(np.uint8), "state": np.stack(self.state).astype(np.float32),
                "action": np.asarray(self.actions, np.float32).reshape(-1, 2),
                "reward": np.asarray(self.rewards, np.float32), "coverage": np.asarray(self.coverage, np.float32),
                "success": np.asarray(self.success), "seed": np.asarray(self.seed, np.int64),
                "source": np.asarray("teleop")}

    def save(self) -> Path | None:
        """Save the episode (if it has steps) and start the next seed. Returns the file, or None if nothing saved."""
        path = None
        if self.actions:
            path = episode_path(self.out_dir, self.seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **self.episode())
            self.saved.append(path)
        self.start(self.seed + 1)
        return path

    def discard(self) -> None:
        """Drop the steps so far and restart from the same start state."""
        self.start(self.seed)

    def close(self, discard_unfinished: bool = False) -> None:
        if self.actions and not discard_unfinished:
            path = episode_path(self.out_dir, self.seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **self.episode())
            self.saved.append(path)
        if self.saved:
            write_manifest(self.out_dir)
        self.env.close()


class TeleopWindow:
    """Matplotlib front end: turns key and mouse events into actions for a ``TeleopRecorder``."""

    def __init__(self, rec: TeleopRecorder, episodes: int, discard_unfinished: bool, fps: int = 25) -> None:
        import matplotlib.pyplot as plt

        self.rec, self.episodes, self.discard_unfinished = rec, int(episodes), discard_unfinished
        self.pressed: set[str] = set()
        self.mouse: np.ndarray | None = None
        self.size = rec.obs["rgb"].shape[0]
        self.fig, self.ax = plt.subplots(figsize=(6, 6.4))
        self.ax.set_axis_off()
        self.im = self.ax.imshow(rec.obs["rgb"], interpolation="nearest")
        self.fig.canvas.mpl_connect("key_press_event", self._key_down)
        self.fig.canvas.mpl_connect("key_release_event", self._key_up)
        self.fig.canvas.mpl_connect("button_press_event", self._mouse)
        self.fig.canvas.mpl_connect("motion_notify_event", self._mouse)
        self.fig.canvas.mpl_connect("button_release_event", self._mouse_up)
        self.fig.canvas.mpl_connect("close_event", lambda e: self._stop())
        self.timer = self.fig.canvas.new_timer(interval=int(1000 / fps))
        self.timer.add_callback(self._tick)
        self.done = False
        self._title()

    def _title(self) -> None:
        r = self.rec
        cov = r.coverage[-1] if r.coverage else 0.0
        self.ax.set_title(f"seed {r.seed}  step {len(r.actions)}/{r.max_steps}  coverage {cov:.2f}  "
                          f"saved {len(r.saved)}/{self.episodes}\narrows/WASD or drag the mouse; Enter saves, "
                          "Backspace restarts, Esc stops", fontsize=8)

    def _key_down(self, e) -> None:
        if e.key in ("escape", "q"):
            self._stop()
        elif e.key == "enter":
            self.rec.save()
        elif e.key == "backspace":
            self.rec.discard()
        elif e.key:
            self.pressed.add(e.key)

    def _key_up(self, e) -> None:
        if e.key:
            self.pressed.discard(e.key)
            self.pressed.discard(e.key.replace("shift+", ""))

    def _mouse(self, e) -> None:
        if e.button == 1 and e.inaxes is self.ax and e.xdata is not None:
            self.mouse = pixel_to_world(e.xdata, e.ydata, self.size)
        elif e.button is None:
            self.mouse = None

    def _mouse_up(self, e) -> None:
        self.mouse = None

    def _tick(self) -> None:
        a = keys_to_action(self.pressed)
        if a is None and self.mouse is not None:
            a = mouse_to_action(self.mouse, self.rec.pusher_xy)
        if a is not None and self.rec.step(a):
            self.rec.save()
        if len(self.rec.saved) >= self.episodes:
            self._stop()
            return
        self.im.set_data(self.rec.obs["rgb"])
        self._title()
        self.fig.canvas.draw_idle()

    def _stop(self) -> None:
        if not self.done:
            self.done = True
            self.timer.stop()
            self.rec.close(self.discard_unfinished)
            import matplotlib.pyplot as plt

            plt.close(self.fig)

    def run(self) -> None:
        import matplotlib.pyplot as plt

        self.timer.start()
        plt.show()
        self._stop()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="dataset folder (chunk_*/episode_*.npz)")
    p.add_argument("--env-id", default="ModoPushT-v0")
    p.add_argument("--first-seed", type=int, default=500_000)
    p.add_argument("--episodes", type=int, default=10, help="stop after this many saved episodes")
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--discard-unfinished", action="store_true")
    a = p.parse_args(argv)
    rec = TeleopRecorder(a.out, a.env_id, a.max_steps, a.first_seed)
    TeleopWindow(rec, a.episodes, a.discard_unfinished).run()
    print(f"saved {len(rec.saved)} episodes in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
