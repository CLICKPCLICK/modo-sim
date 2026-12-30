# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""DROID pick-and-place loader (#419) on an offline LeRobot v3 fixture."""

import json

import numpy as np
import pandas as pd
import pytest

from modo_sim.real.droid import is_pick_place, load_droid

TASKS = {0: ["pick up the red cup and place it in the bowl"], 1: ["open the drawer"], 2: ["put the marker in the box"]}


def _dataset(root, success_flags=None):
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    feats = {"observation.state": {"dtype": "float32", "shape": [8]}, "action": {"dtype": "float32", "shape": [7]}}
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 15, "features": feats}))
    frames = []
    for e in TASKS:
        n = 5
        d = {"observation.state": [np.zeros(8, np.float32)] * n, "action": [np.zeros(7, np.float32)] * n,
             "episode_index": np.full(n, e), "frame_index": np.arange(n), "timestamp": np.arange(n) / 15.0}
        if success_flags is not None:
            d["next.success"] = np.r_[np.zeros(n - 1, bool), [success_flags[e]]]
        frames.append(pd.DataFrame(d))
    pd.concat(frames).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame({"episode_index": list(TASKS), "tasks": list(TASKS.values()), "length": [5, 5, 5]}).to_parquet(
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    return root


def test_task_filter():
    assert is_pick_place(["Pick the apple"]) and not is_pick_place(["open the drawer"])
    assert not is_pick_place(["unpacked"])     # whole words only


def test_folder_outcome(tmp_path):
    eps = load_droid(_dataset(tmp_path), outcome="failure")
    assert [e.metadata["dataset_episode"] for e in eps] == [0, 2]
    assert all(e.success is False and e.licence == "CC BY 4.0" for e in eps)


def test_column_outcome_and_refusals(tmp_path):
    eps = load_droid(_dataset(tmp_path / "a", {0: True, 1: True, 2: False}), outcome="column")
    assert [e.success for e in eps] == [True, False]
    with pytest.raises(ValueError, match="outcome"):
        load_droid(tmp_path / "a", outcome="guess")
    with pytest.raises(ValueError, match="next.success"):
        load_droid(_dataset(tmp_path / "b"), outcome="column")
