# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Resumable dynamics training (issue #245): a run stopped after a checkpoint continues bit for bit."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _trainer():
    spec = importlib.util.spec_from_file_location("train_world_model", ROOT / "training" / "train_world_model.py")
    tw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tw)
    return tw


def _setup(tmp_path, every):
    from modo_sim.neural.world_model import ModoWorldModel, WorldModelConfig

    tmp_path.mkdir(parents=True, exist_ok=True)   # main() creates --out before training
    rng = np.random.default_rng(0)
    n_ep, T = 3, 12
    d = {"states": rng.uniform(-0.1, 0.1, (n_ep * T, 11)).astype(np.float32),
         "actions": rng.uniform(-1, 1, (n_ep * T, 2)).astype(np.float32),
         "starts": np.arange(0, n_ep * T + 1, T)}
    d["states"][:, 6], d["states"][:, 7] = 1.0, 0.0
    torch.manual_seed(0)
    model = ModoWorldModel(WorldModelConfig(dyn_width=16))
    latents = torch.rand(n_ep * T, 16, 8, 8) * 2 - 1
    args = argparse.Namespace(unroll=2, batch=4, dyn_steps=6, ctx_noise=0.1, velocity_weight=1.0, probe_weight=1.0,
                              log_every=100, seed=0, device="cpu", out=tmp_path, checkpoint_every=every)
    return model, d, latents, args


def _weights(model):
    return {k: v.clone() for k, v in model.dynamics.state_dict().items()}


def test_a_stopped_run_resumes_bit_for_bit(tmp_path, monkeypatch):
    tw = _trainer()
    model, d, lat, args = _setup(tmp_path / "full", 3)
    torch.manual_seed(1)
    tw.train_dynamics(model, d, lat, [0, 1, 2], args)
    full = _weights(model)
    assert not (tmp_path / "full" / "dyn_checkpoint.pt").exists()      # removed when the run finishes

    model, d, lat, args = _setup(tmp_path / "cut", 3)
    real, calls = torch.nn.utils.clip_grad_norm_, [0]

    def stop_at_step_5(*a, **k):
        calls[0] += 1
        if calls[0] == 5:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", stop_at_step_5)
    torch.manual_seed(1)
    with pytest.raises(KeyboardInterrupt):
        tw.train_dynamics(model, d, lat, [0, 1, 2], args)
    assert (tmp_path / "cut" / "dyn_checkpoint.pt").exists()            # saved after step 3
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", real)

    model, d, lat, args = _setup(tmp_path / "cut", 3)                    # a fresh process: new model, same --out
    torch.manual_seed(123)                                               # the checkpoint restores the RNG itself
    tw.train_dynamics(model, d, lat, [0, 1, 2], args)
    resumed = _weights(model)
    assert all(torch.equal(full[k], resumed[k]) for k in full)


def test_default_saves_no_checkpoint_and_other_settings_are_refused(tmp_path):
    tw = _trainer()
    model, d, lat, args = _setup(tmp_path, 0)
    tw.train_dynamics(model, d, lat, [0, 1, 2], args)
    assert not list(tmp_path.iterdir())
    model, d, lat, args = _setup(tmp_path, 2)
    args.dyn_steps = 3
    tw._save_dyn_checkpoint(tmp_path / "dyn_checkpoint.pt", 2, model,
                            *(lambda o: (o, torch.optim.lr_scheduler.CosineAnnealingLR(o, 3)))(
                                torch.optim.AdamW(model.dynamics.parameters())),
                            np.random.default_rng(0), args)
    args.dyn_steps = 6
    with pytest.raises(ValueError, match="other settings"):
        tw.train_dynamics(model, d, lat, [0, 1, 2], args)
