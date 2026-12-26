# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Template: score a frame-predicting world model through the standard pose reader.

A world model that predicts images needs only ``context``, ``name``, ``reset(frames, actions)`` and
``step(action) -> (128, 128, 3) uint8 frame``. The benchmark reads every real and imagined frame with
``modo_sim.bench.pose_reader``, the same way for every image model. Replace ``ToyFrameModel`` with your own.

The toy model here is deliberately simple. It keeps the last real frame and moves only the pusher's red pixels by
the commanded motion (an action of 1.0 is 2 cm), so the block never moves. It scores like a "frozen block"
world model, a lower reference for image models.

Run it from this folder (the benchmark imports ``package.module:Class`` from the working folder):

    cd examples
    modo-eval --world-model frames:frame_model_template:ToyFrameModel --track quick
    # or, with full control:
    python ../benchmarks/fidelity.py --world-model frames:frame_model_template:ToyFrameModel --seeds 5 --horizon 150
"""

from __future__ import annotations

import numpy as np

from modo_sim.bench.pose_reader import PUSHER_Z, project, red_mask

ACTION_SCALE = 0.02   # metres per unit delta action


class ToyFrameModel:
    """Next frame = last frame with the pusher's red pixels moved by the commanded delta."""

    name = "toy_frame_model"
    context = 2

    def reset(self, frames: np.ndarray, actions: np.ndarray) -> None:
        """Context: ``frames`` (K, 128, 128, 3) uint8 and the K-1 delta actions between them."""
        self.frame = np.asarray(frames[-1], np.uint8).copy()
        mask = red_mask(self.frame) > 0.5
        # Table colour to fill the pixels the pusher leaves: the most common colour outside the pusher.
        cols, counts = np.unique(self.frame[~mask].reshape(-1, 3), axis=0, return_counts=True)
        self.background = cols[np.argmax(counts)]

    def step(self, action: np.ndarray) -> np.ndarray:
        """One delta action (2,) in [-1, 1] -> the next frame (128, 128, 3) uint8."""
        dx, dy = np.clip(np.asarray(action, float), -1, 1) * ACTION_SCALE
        c0, c1 = project(np.array([[0.0, 0.0, PUSHER_Z], [dx, dy, PUSHER_Z]]))
        dcol, drow = int(round(c1[0] - c0[0])), int(round(c1[1] - c0[1]))
        mask = red_mask(self.frame) > 0.5
        rows, cols = np.nonzero(mask)
        out = self.frame.copy()
        out[rows, cols] = self.background
        r2, k2 = rows + drow, cols + dcol
        keep = (r2 >= 0) & (r2 < out.shape[0]) & (k2 >= 0) & (k2 < out.shape[1])
        out[r2[keep], k2[keep]] = self.frame[rows[keep], cols[keep]]
        self.frame = out
        return out
