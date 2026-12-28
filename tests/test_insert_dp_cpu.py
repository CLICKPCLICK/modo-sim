# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Small CPU Diffusion Policy config for ModoInsert-v0 (issue #417): 50 steps, resume equals uninterrupted."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("train_diffusion_insert", ROOT / "training" / "train_diffusion.py")
td = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(td)


@pytest.fixture(scope="module")
def insert_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("ins") / "data"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--env-id", "ModoInsert-v0",
                        "--policy", "expert", "--episodes", "3", "--first-seed", "0", "--max-steps", "40",
                        "--workers", "1", "--out", str(out)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-1500:]
    return out


def _args(tmp_path, name, **kw):
    a = dict(steps=50, batch=16, obs_horizon=2, pred_horizon=8, action_horizon=4, dims=[8, 16, 32], absolute=False,
             seed=0, log_every=10_000, ckpt_every=0, device="cpu", save=tmp_path / f"{name}.pt", resume=None,
             batch_order="seeded", stop_after=None)
    a.update(kw)
    return argparse.Namespace(**a)


def test_seeded_batches_do_not_depend_on_the_start_step():
    full = [b.tolist() for _, b in zip(range(12), td.seeded_batches(10, 3, 7, 0))]
    late = [b.tolist() for _, b in zip(range(7), td.seeded_batches(10, 3, 7, 5))]
    assert late == full[5:]
    assert sorted(sum(full[:3], [])) == sorted(set(sum(full[:3], [])))           # one epoch: no index twice
    with pytest.raises(ValueError):
        next(td.seeded_batches(2, 3, 0, 0))


def test_fifty_steps_resume_equals_uninterrupted(insert_data, tmp_path):
    eps = td.load_episodes(insert_data, only_success=False, env_id="ModoInsert-v0")
    _, ema_full = td.train(eps, _args(tmp_path, "full"))
    state = tmp_path / "state.pt"
    first = _args(tmp_path, "part", resume=state, stop_after=25)
    td.train(eps, first)
    assert len(first.losses) == 25 and torch.load(state, weights_only=True)["step"] == 25
    second = _args(tmp_path, "part", resume=state)
    _, ema_resumed = td.train(eps, second)
    assert len(second.losses) == 25
    for (k, a), b in zip(ema_full.state_dict().items(), ema_resumed.state_dict().values()):
        assert torch.equal(a, b), k


def test_preset_defaults_and_explicit_options(insert_data, tmp_path, monkeypatch):
    seen = {}

    def fake_train(episodes, args):
        seen.update(vars(args))
        raise SystemExit(0)

    monkeypatch.setattr(td, "train", fake_train)
    with pytest.raises(SystemExit):
        td.main(["--preset", "insert-cpu", "--data", str(insert_data), "--include-failures", "--batch", "8",
                 "--save", str(tmp_path / "x.pt")])
    assert seen["env_id"] == "ModoInsert-v0" and seen["dims"] == [32, 64, 128] and seen["batch_order"] == "seeded"
    assert seen["steps"] == 30_000 and seen["ckpt_every"] == 1_000
    assert seen["batch"] == 8                                                      # the explicit option wins
    with pytest.raises(SystemExit):
        td.main(["--data", str(insert_data), "--stop-after", "5"])                 # needs --resume
