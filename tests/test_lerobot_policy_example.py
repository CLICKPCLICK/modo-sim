# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The public LeRobot evaluation example works with a stand-in policy."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "evaluate_lerobot_policy.py"
_SPEC = importlib.util.spec_from_file_location("evaluate_lerobot_policy", _EXAMPLE)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
evaluate = _MODULE.evaluate


class StandInPolicy:
    def reset(self, seed: int) -> None:
        self.seed = seed

    def __call__(self, history: list[np.ndarray]) -> np.ndarray:
        assert history and history[-1].shape == (11,)
        return np.zeros(2, dtype=np.float32)


def test_example_evaluates_standin_policy_on_cpu() -> None:
    successes, total = evaluate(StandInPolicy(), episodes=1, seed=8, max_episode_steps=2)

    assert 0 <= successes <= total == 1


def test_example_rejects_zero_episodes() -> None:
    with pytest.raises(ValueError, match="episodes must be at least 1"):
        evaluate(StandInPolicy(), episodes=0)
