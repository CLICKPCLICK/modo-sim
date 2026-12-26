# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""[EXPERIMENTAL] State-based world models for the state-context track (issue #254).

``EnsembleStateWM`` is Modo's PETS-style ensemble (``modo_sim.neural.ensemble_dynamics``, issue #118) started from
the true context states instead of poses read from the context frames:

    MODO_ENSEMBLE_CKPT=runs/ensemble/ensemble.pt \\
        modo-eval --track quick-state --world-model modo_sim.bench.state_models:EnsembleStateWM

``modo-eval`` wraps any model on a state track in ``StateContext`` (see ``world_model_api``), which hands it the
context states. A template for your own model is ``examples/state_model_template.py``.
"""

from __future__ import annotations

import numpy as np

from modo_sim.bench.world_model_api import POSE_IDX
from modo_sim.neural.ensemble_dynamics import EnsembleDynamicsWM


class EnsembleStateWM(EnsembleDynamicsWM):
    """The PETS-style ensemble, started from the last true context state (11-D)."""

    name = "ensemble_dynamics_state"
    state_context = True

    def reset(self, frames, actions, states=None):
        """Start from ``states[-1]``; return the context poses taken from ``states`` (K, 6)."""
        if states is None:
            raise ValueError("EnsembleStateWM reads the context states: run it on a state track "
                             "(modo-eval --track quick-state or mixed-state)")
        s = np.asarray(states, np.float32)
        self.s = s[-1].copy()
        self.last_uncertainty = 0.0
        return s[:, POSE_IDX].copy()


__all__ = ["EnsembleStateWM"]
