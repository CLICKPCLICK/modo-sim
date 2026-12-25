# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The ground-truth cache key of scripted policies follows their source code (issue #137)."""

import hashlib
import inspect

import mujoco
import numpy as np
import pytest
import torch

from modo_sim import __version__
from modo_sim.bench import fidelity as fb
from modo_sim.physics.mujoco_backend import DEFAULT_SCENE_PATH

SCRIPTED = [("expert", 0.0), ("cem", 0.0), ("chase", 0.5), ("sched", "ramp", 1.0), ("mpc", 8, 4)]


@pytest.mark.parametrize("spec", SCRIPTED)
def test_scripted_fingerprints_carry_a_source_hash(spec):
    fp = fb.make_policy(spec).fingerprint
    assert "|src:" in fp and fp.startswith(fb.make_policy(spec).name)


@pytest.mark.parametrize("spec", SCRIPTED)
def test_editing_the_planner_source_changes_the_key(spec, monkeypatch):
    pol = fb.make_policy(spec)
    before = fb._ground_truth_key(pol, "ModoPushT-v0")
    real = inspect.getsource
    monkeypatch.setattr(inspect, "getsource", lambda o: real(o) + "\n# edited")
    fb._source_digest.cache_clear()
    try:
        after = fb._ground_truth_key(pol, "ModoPushT-v0")
    finally:
        monkeypatch.undo()
        fb._source_digest.cache_clear()
    assert after != before and fb._ground_truth_key(pol, "ModoPushT-v0") == before


def test_checkpoint_and_simple_policy_keys_are_unchanged(tmp_path):
    from modo_sim.policies.bc import MLPPolicy

    path = tmp_path / "bc_tiny.pt"
    torch.save({"state_dict": MLPPolicy(11, 2).state_dict(), "chunk": 1, "execute": 1}, path)
    bc = fb.make_policy(("bc", str(path)))
    scene = hashlib.sha256(DEFAULT_SCENE_PATH.read_bytes()).hexdigest()
    old = lambda fp: hashlib.sha256("|".join([fp, scene, __version__, mujoco.__version__]).encode()).hexdigest()[:12]  # noqa: E731
    assert fb._ground_truth_key(bc, "ModoPushT-v0") == old(hashlib.sha256(path.read_bytes()).hexdigest())
    for spec in [("random",), ("hold",)]:
        p = fb.make_policy(spec)
        assert p.fingerprint == p.name and fb._ground_truth_key(p, "ModoPushT-v0") == old(p.name)


def test_cache_is_reused_with_the_new_key(tmp_path):
    pol = fb.make_policy(("expert", 0.5))
    b = fb.MujocoBackend()
    first = fb.cached_ground_truth(tmp_path, pol, 200000, 6, 1, True, b)
    files = list(tmp_path.glob("*.npz"))
    assert len(files) == 1 and fb._ground_truth_key(pol, "ModoPushT-v0") in files[0].name
    mtime = files[0].stat().st_mtime_ns
    second = fb.cached_ground_truth(tmp_path, fb.make_policy(("expert", 0.5)), 200000, 6, 1, True, b)
    assert files[0].stat().st_mtime_ns == mtime and len(list(tmp_path.glob("*.npz"))) == 1
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[4], second[4])
