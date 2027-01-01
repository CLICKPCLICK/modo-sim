# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Synthetic ArmnetBench v0.1 metadata and packed LeRobot v3 frames. No dataset or video needed."""
import json

import numpy as np
import pandas as pd
import pytest

from modo_sim.real import read_episodes, write_episodes
from modo_sim.real.armnetbench import load_armnetbench


def _fixture(root, width=6):
    meta = root / "meta" / "episodes" / "chunk-000"
    data = root / "data" / "chunk-000"
    for folder in (meta, data):
        folder.mkdir(parents=True)
    robot = {"shape": [width], "dtype": "float32"}
    info = {"codebase_version": "v3.0", "fps": 20, "robot_type": "so-101",
            "features": {"observation.state": robot, "action": robot, "top": {"dtype": "video"}},
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    entries = [
        ("insert", "teleoperated", "", "successful"),
        ("insert", "molmoact2", "fixture/old", "suboptimal"),
        ("insert", "molmoact2", "fixture/new", "successful"),
        ("remove", "act", "fixture/tool", "failure"),
    ]
    rows, frames = [], []
    for i, (task, policy, repo, label) in enumerate(entries):
        rows.append({"episode_index": i, "tasks": [task], "length": 2, "success": int(label == "successful"),
                     "success_class": label, "policy_repo_id": repo, "policy_type": policy,
                     "videos/top/chunk_index": 0, "videos/top/file_index": 3,
                     "videos/top/from_timestamp": i / 10, "videos/top/to_timestamp": (i + 1) / 10})
        for j in (1, 0):
            frames.append({"episode_index": i, "frame_index": j, "timestamp": j / 20,
                           "observation.state": np.full(width, i + j, np.float32),
                           "action": np.full(width, i - j, np.float32),
                           "next.reward": [float(j == 1 and label == "successful")], "next.done": [bool(j)]})
    path = meta / "file-000.parquet"
    pd.DataFrame(rows[::-1]).to_parquet(path, index=False)
    pd.DataFrame(frames).to_parquet(data / "file-000.parquet", index=False)
    return path


@pytest.mark.parametrize("width", [6, 12])
def test_load_armnetbench(tmp_path, width):
    _fixture(tmp_path, width)
    records = load_armnetbench(tmp_path)
    assert [r.success for r in records] == [False, True, False]
    assert [r.metadata["success_class"] for r in records] == ["suboptimal", "successful", "failure"]
    assert [r.policy_id for r in records] == ["fixture/old", "fixture/new", "fixture/tool"]
    assert [r.metadata["policy_type"] for r in records] == ["molmoact2", "molmoact2", "act"]
    first = records[0]
    assert ("bimanual" in first.source) == (width == 12)
    assert first.observations["state"].shape == first.actions.shape == (2, width)
    np.testing.assert_array_equal(first.observations["state"][:, 0], [1, 2])
    np.testing.assert_array_equal(first.actions[:, 0], [1, 0])
    assert first.task == "insert" and first.rate_hz == 20 and "videos" not in first.metadata
    assert first.licence == "Apache-2.0" and "2607.24481" in first.citation
    write_episodes(tmp_path / "records", records)
    assert read_episodes(tmp_path / "records")[0].metadata["success_class"] == "suboptimal"


def test_filters_and_video_references(tmp_path):
    _fixture(tmp_path)
    demo, run = load_armnetbench(tmp_path, task="insert", episodes=[0, 2, 3], include_demos=True, videos=True)
    assert demo.policy_id is None and demo.metadata["policy_type"] == "teleoperated"
    assert run.metadata["dataset_episode"] == 2
    assert run.metadata["videos"]["top"] == {"path": "videos/top/chunk-000/file-003.mp4",
                                             "from_timestamp": 0.2, "to_timestamp": 0.3}
    assert load_armnetbench(tmp_path, episodes=[0]) == []
    with pytest.raises(ValueError, match="missing metadata"):
        load_armnetbench(tmp_path, episodes=[84])


@pytest.mark.parametrize("column,value,error", [
    ("success", 1, "inconsistent"), ("success_class", "unknown", "unknown"),
    ("length", 3, "incomplete"), ("episode_index", 7, "missing frames"),
    ("episode_index", 2, "duplicate"), ("policy_repo_id", "", "missing ArmnetBench policy"),
])
def test_bad_episode(tmp_path, column, value, error):
    path = _fixture(tmp_path)
    rows = pd.read_parquet(path)
    rows.loc[rows.episode_index == 1, column] = value
    rows.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=error):
        load_armnetbench(tmp_path)
