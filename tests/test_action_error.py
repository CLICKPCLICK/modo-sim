# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World-model action error on a policy's own transitions (issue #430)."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import wm_action_error as wae  # noqa: E402

from modo_sim.bench.action_error import episode_errors, pose_errors, summarise, window_starts  # noqa: E402
from modo_sim.bench.world_model_api import POSE_IDX, WorldModelAPI  # noqa: E402


def _episode(T: int = 12, seed: int = 0):
    """Synthetic episode: states drift with the actions; frames carry the step index in their first pixel."""
    rng = np.random.default_rng(seed)
    deltas = rng.uniform(-1, 1, (T, 2)).astype(np.float32)
    states = np.zeros((T + 1, 11))
    states[0, 6] = 1.0                                  # cos(yaw) = 1
    for t in range(T):
        states[t + 1] = states[t]
        states[t + 1, :2] += 0.02 * deltas[t]
        states[t + 1, 4:6] += 0.01 * deltas[t]
        yaw = np.arctan2(states[t, 7], states[t, 6]) + 0.05
        states[t + 1, 6:8] = np.cos(yaw), np.sin(yaw)
    frames = np.zeros((T + 1, 4, 4, 3), np.uint8)
    frames[:, 0, 0, 0] = np.arange(T + 1)
    return frames, deltas, states


class Lookup(WorldModelAPI):
    """Privileged toy model: knows the episode and returns the true next pose, plus a fixed block offset."""

    name, context, privileged, batched = "lookup", 2, True, True

    def __init__(self, states, offset_cm=0.0, context=2):
        self.states, self.offset, self.context = states, offset_cm / 100, context

    def reset_batch(self, frames, actions, states=None):
        assert states is not None and actions.shape[1] == self.context - 1
        self.t = frames[:, -1, 0, 0, 0].astype(int)       # index of the newest context frame
        return states[..., POSE_IDX]

    def step_batch(self, actions):
        self.t = self.t + 1
        pose = self.states[self.t][:, POSE_IDX].copy()
        pose[:, 2] += self.offset
        return pose


def test_window_starts():
    assert window_starts(10, 2, 1).tolist() == list(range(9))          # windows 0..8, last target is state 10
    assert window_starts(10, 3, 2).tolist() == list(range(7))
    assert window_starts(10, 2, 1, stride=4).tolist() == [0, 4, 8]
    assert window_starts(1, 3, 1).size == 0
    with pytest.raises(ValueError):
        window_starts(10, 0, 1)


def test_pose_errors_units_and_yaw_wrap():
    true = np.zeros((1, 11))
    true[0, 6:8] = np.cos(np.radians(179)), np.sin(np.radians(179))
    pred = np.array([[0.03, 0.04, 0.01, 0.0, np.cos(np.radians(-179)), np.sin(np.radians(-179))]])
    e = pose_errors(pred, true)
    assert e["pusher_cm"][0] == pytest.approx(5.0) and e["block_cm"][0] == pytest.approx(1.0)
    assert e["yaw_deg"][0] == pytest.approx(2.0)                        # across +-180, not 358


@pytest.mark.parametrize("k", [1, 3])
def test_exact_model_has_zero_error_and_offset_is_measured(k):
    frames, deltas, states = _episode()
    zero = episode_errors(Lookup(states), frames, deltas, states, k=k)
    assert len(zero["block_cm"]) == len(window_starts(len(deltas), 2, k))
    assert all(np.allclose(v, 0) for v in zero.values())
    off = episode_errors(Lookup(states, offset_cm=0.5), frames, deltas, states, k=k)
    assert np.allclose(off["block_cm"], 0.5) and np.allclose(off["pusher_cm"], 0)


def test_batching_and_longer_context_do_not_change_the_errors():
    frames, deltas, states = _episode(T=20, seed=3)

    class Noisy(Lookup):
        def step_batch(self, actions):
            pose = super().step_batch(actions)
            pose[:, 3] += 0.001 * self.t                 # error depends only on the target step
            return pose

    a = episode_errors(Noisy(states), frames, deltas, states, k=2, batch=256)
    b = episode_errors(Noisy(states), frames, deltas, states, k=2, batch=3)
    assert all(np.array_equal(a[f], b[f]) for f in a)
    c = episode_errors(Noisy(states, context=4), frames, deltas, states, k=2)
    assert len(c["block_cm"]) == len(window_starts(20, 4, 2))


def test_unprivileged_model_gets_no_states():
    frames, deltas, states = _episode()

    class Blind(Lookup):
        privileged = False

        def reset_batch(self, frames, actions, states=None):
            assert states is None
            self.t = frames[:, -1, 0, 0, 0].astype(int)
            return np.zeros((len(frames), self.context, 6))

    assert episode_errors(Blind(states), frames, deltas, states)["block_cm"].max() == pytest.approx(0)


def test_shapes_and_summary_checks():
    frames, deltas, states = _episode()
    with pytest.raises(ValueError, match="T\\+1"):
        episode_errors(Lookup(states), frames[:-1], deltas, states)
    s = summarise([episode_errors(Lookup(states, 1.0), frames, deltas, states)] * 2)
    assert s["n_windows"] == 2 * 11 and s["block_cm_mean"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no windows"):
        summarise([])
    with pytest.raises(ValueError, match="non-finite"):
        summarise([{"block_cm": np.array([np.nan]), "yaw_deg": np.zeros(1), "pusher_cm": np.zeros(1)}])


def test_seed_guard_and_policy_names(tmp_path):
    wae.check_seeds(100_000, 10)
    for first in (199_995, 200_000, 650_000, 900_000):
        with pytest.raises(ValueError, match="overlap"):
            wae.check_seeds(first, 10)
    wae.check_seeds(1_000_000, 5)
    assert wae.policy_spec("expert_eps0.25") == ("expert", 0.25)
    assert wae.policy_spec("random") == ("random",) and wae.policy_spec("hold") == ("hold",)
    (tmp_path / "dp_pusht_state_step10000.pt").write_bytes(b"x")
    assert wae.policy_spec("dp_pusht_state_step10000", tmp_path)[0] == "dp"
    with pytest.raises(FileNotFoundError):
        wae.policy_spec("dp_pusht_state_step30000", tmp_path)
    with pytest.raises(ValueError):
        wae.policy_spec("mystery")


def test_script_writes_a_baseline_scores_file_and_resumes(tmp_path):
    out = tmp_path / "ae.json"
    args = ["--world-model", "oracle", "--world-model", "frozen", "--policies", "expert_eps0", "hold",
            "--episodes", "1", "--horizon", "6", "--out", str(out)]
    assert wae.main(args) == 0
    d = json.loads(out.read_text())
    assert d["kind"] == "baseline_scores" and d["higher_is_better"] is False and len(d["replicates"]) == 2
    oracle, frozen = d["replicates"]
    assert oracle["expert_eps0"] == pytest.approx(0, abs=1e-6) and oracle["hold"] == pytest.approx(0, abs=1e-6)
    assert frozen["hold"] == pytest.approx(0, abs=1e-6)                  # nothing moves, nothing to get wrong
    assert d["per_model"][0]["policies"]["hold"]["n_windows"] == 5
    assert not Path(str(out) + ".partial.sqlite3").exists()
    # a partial file from an interrupted run is refused without --resume, reused with it
    wae.Checkpoint.start(tmp_path / "b.json", {"other": 1})
    with pytest.raises(ValueError, match="Partial run exists"):
        wae.main(args[:-1] + [str(tmp_path / "b.json")])
