# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Synthetic ArmnetBench v0.1 metadata and packed LeRobot v3 frames. No dataset or video needed."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from modo_sim.real import armnetbench, read_episodes, write_episodes
from modo_sim.real.armnetbench import load_armnetbench


def _fixture(root, width=6, ids=(0, 1, 2, 3)):
    meta = root / "meta" / "episodes" / "chunk-000"
    data = root / "data" / "chunk-000"
    for folder in (meta, data):
        folder.mkdir(parents=True)
    robot = {"shape": [width], "dtype": "float32"}
    info = {"codebase_version": "v3.0", "fps": 20, "robot_type": "so-101",
            "features": {"observation.state": robot, "action": robot, "observation.images.top": {"dtype": "video"}},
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
        rows.append({"episode_index": ids[i], "tasks": [task], "length": 2, "success": int(label == "successful"),
                     "data/chunk_index": 0, "data/file_index": 0, "dataset_from_index": i * 2,
                     "dataset_to_index": (i + 1) * 2, "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0,
                     "success_class": label, "policy_repo_id": repo, "policy_type": policy,
                     "videos/observation.images.top/chunk_index": 0, "videos/observation.images.top/file_index": 3,
                     "videos/observation.images.top/from_timestamp": i / 10, "videos/observation.images.top/to_timestamp": (i + 1) / 10})
        for j in (1, 0):
            frames.append({"episode_index": ids[i], "frame_index": j, "timestamp": np.float32(j / 20),
                           "index": i * 2 + j, "task_index": int(task == "remove"),
                           "observation.state": np.full(width, i + j, np.float32),
                           "action": np.full(width, i - j, np.float32),
                           "next.reward": np.float32(j == 1 and label == "successful"), "next.done": bool(j)})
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
    assert run.metadata["videos"]["observation.images.top"] == {
        "path": "videos/observation.images.top/chunk-000/file-003.mp4", "from_timestamp": 0.2, "to_timestamp": 0.3,
    }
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


@pytest.mark.parametrize("width,ids,total", [
    (6, (0, 75, 90, 105), 420),
    (12, (0, 90, 120, 609), 180),
])
def test_paper_candidate(tmp_path, monkeypatch, width, ids, total):
    table = _fixture(tmp_path, width, ids)
    with pytest.raises(ValueError, match="pinned"):
        load_armnetbench(tmp_path, paper_candidate=True)
    with pytest.raises(ValueError, match="teleoperated"):
        load_armnetbench(tmp_path, paper_candidate=True, include_demos=True)

    # Replace only the digest. Exercise the real ranges on one demo, one retained run
    # and one exclusion of each kind. The two releases handle episode 90 differently.
    _, starts, inferred = armnetbench._PAPER_CANDIDATE[width]
    monkeypatch.setitem(armnetbench._PAPER_CANDIDATE, width,
                        (sha256(table.read_bytes()).hexdigest(), starts, inferred))
    assert len(armnetbench._candidate_exclusions(tmp_path, width)) == total
    run, = load_armnetbench(tmp_path, paper_candidate=True)
    assert run.metadata["dataset_episode"] == ids[2] and run.metadata["paper_candidate"]
    assert load_armnetbench(tmp_path, paper_candidate=True, task="remove") == []
    assert load_armnetbench(tmp_path, paper_candidate=True, episodes=ids[:2]) == []
    assert len(load_armnetbench(tmp_path)) == 3
