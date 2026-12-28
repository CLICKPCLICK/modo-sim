# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Generic LeRobot loader into RealEpisode (issue #489), on fixtures in the v3 and v2 layouts: no download."""
import json

import numpy as np
import pandas as pd
import pytest

from modo_sim.real import read_episodes, write_episodes
from modo_sim.real.lerobot import ColumnMap, load_lerobot, read_info

CMAP = ColumnMap(source="fixture/pusht_real", robot="ur5", task="push-t", licence="CC BY 4.0", citation="fixture")
LENS = {0: 6, 1: 4, 2: 5}


def _frames(e, n, fps=10.0):
    rng = np.random.default_rng(e)
    return pd.DataFrame({
        "observation.state": [rng.normal(size=8).astype(np.float32) for _ in range(n)],
        "action": [rng.normal(size=7).astype(np.float32) for _ in range(n)],
        "timestamp": (np.arange(n) / fps).astype(np.float32),
        "episode_index": np.full(n, e, np.int64),
        "frame_index": np.arange(n, dtype=np.int64),
        "next.reward": np.r_[np.zeros(n - 1), [1.0 if e != 1 else 0.2]].astype(np.float32),
        "next.done": np.r_[np.zeros(n - 1, bool), [True]],
        "next.success": np.r_[np.zeros(n - 1, bool), [e != 1]],
        "index": np.arange(n, dtype=np.int64),
        "task_index": np.zeros(n, np.int64),
    })


FEATURES = {
    "observation.images.image": {"dtype": "video", "shape": [240, 320, 3]},
    "observation.state": {"dtype": "float32", "shape": [8]}, "action": {"dtype": "float32", "shape": [7]},
    "timestamp": {"dtype": "float32", "shape": [1]}, "episode_index": {"dtype": "int64", "shape": [1]},
    "frame_index": {"dtype": "int64", "shape": [1]}, "next.reward": {"dtype": "float32", "shape": [1]},
}


def _v3(root):
    """Episodes 0 and 1 in data file 0, episode 2 in data file 1, frames shuffled inside each file."""
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    info = {"codebase_version": "v3.0", "fps": 10, "chunks_size": 1000,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", "features": FEATURES}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    f0 = pd.concat([_frames(0, LENS[0]), _frames(1, LENS[1])]).sample(frac=1.0, random_state=0)
    f0.to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    _frames(2, LENS[2]).to_parquet(root / "data" / "chunk-000" / "file-001.parquet")
    starts = np.cumsum([0, LENS[0], LENS[1]])
    pd.DataFrame({
        "episode_index": [0, 1, 2], "data/chunk_index": [0, 0, 0], "data/file_index": [0, 0, 1],
        "videos/observation.images.image/chunk_index": [0, 0, 0],
        "videos/observation.images.image/file_index": [0, 0, 1],
        "videos/observation.images.image/from_timestamp": [0.0, starts[1] / 10, 0.0],
        "videos/observation.images.image/to_timestamp": [starts[1] / 10, starts[2] / 10, LENS[2] / 10],
        "tasks": [["push the T"], ["push the T"], ["push the T"]], "length": [LENS[0], LENS[1], LENS[2]],
        "stats/action/mean": [[0.0] * 7] * 3,
    }).to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    return root


def _v2(root):
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    info = {"codebase_version": "v2.1", "fps": 30, "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": FEATURES}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    for e, n in LENS.items():
        _frames(e, n, fps=30.0).to_parquet(root / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
    return root


def test_v3_layout(tmp_path):
    eps = load_lerobot(_v3(tmp_path), CMAP)
    assert [e.metadata["dataset_episode"] for e in eps] == [0, 1, 2]
    assert [e.steps for e in eps] == [LENS[0], LENS[1], LENS[2]]
    for e in eps:
        k = e.metadata["dataset_episode"]
        ref = _frames(k, LENS[k])
        np.testing.assert_array_equal(e.observations["state"], np.stack(ref["observation.state"]))
        np.testing.assert_array_equal(e.actions, np.stack(ref["action"]))
        np.testing.assert_array_equal(e.observations["frame_index"], np.arange(LENS[k]))
        assert e.observations["state"].shape == (LENS[k], 8) and e.actions.shape == (LENS[k], 7)
        assert e.rate_hz == 10.0 and e.success is None and e.licence == "CC BY 4.0"
        assert e.metadata["codebase_version"] == "v3.0" and e.metadata["tasks"] == ["push the T"]
        assert "videos" not in e.metadata
    assert eps[1].episode_id == "fixture/pusht_real/000001"


def test_success_from_a_column_or_the_reward(tmp_path):
    root = _v3(tmp_path)
    by_col = load_lerobot(root, ColumnMap(**{**CMAP.to_dict(), "success": "next.success"}))
    assert [e.success for e in by_col] == [True, False, True]
    by_reward = load_lerobot(root, ColumnMap(**{**CMAP.to_dict(), "reward_success_threshold": 0.5}))
    assert [e.success for e in by_reward] == [True, False, True]
    any_rule = load_lerobot(root, ColumnMap(**{**CMAP.to_dict(), "success": "next.done", "success_rule": "any"}))
    assert all(e.success for e in any_rule)


def test_videos_and_subset(tmp_path):
    eps = load_lerobot(_v3(tmp_path), CMAP, episodes=[1, 2], videos=True)
    assert [e.metadata["dataset_episode"] for e in eps] == [1, 2]
    v = eps[0].metadata["videos"]["observation.images.image"]
    assert v == {"path": "videos/observation.images.image/chunk-000/file-000.mp4", "from_timestamp": 0.6,
                 "to_timestamp": 1.0}
    assert eps[1].metadata["videos"]["observation.images.image"]["path"].endswith("file-001.mp4")


def test_v2_layout(tmp_path):
    eps = load_lerobot(_v2(tmp_path), CMAP, videos=True)
    assert [e.steps for e in eps] == [LENS[0], LENS[1], LENS[2]] and eps[0].rate_hz == 30.0
    assert eps[2].metadata["videos"]["observation.images.image"]["path"] == \
        "videos/chunk-000/observation.images.image/episode_000002.mp4"


def test_mapping_from_json_and_errors(tmp_path):
    root = _v3(tmp_path)
    m = tmp_path / "mapping.json"
    m.write_text(json.dumps({"source": "x/y", "robot": "so-100", "state": "observation.state", "action": None,
                             "extra": ["next.reward"]}))
    cmap = ColumnMap.from_json(m)
    eps = load_lerobot(root, cmap)
    assert eps[0].actions.shape == (0, 0) and "next.reward" in eps[0].observations and eps[0].robot == "so-100"
    with pytest.raises(ValueError, match="unknown mapping keys"):
        ColumnMap.from_dict({"source": "x", "states": "observation.state"})
    with pytest.raises(ValueError, match="no column"):
        load_lerobot(root, ColumnMap(source="x", state="observation.pose"))
    with pytest.raises(ValueError, match="success_rule"):
        ColumnMap(source="x", success_rule="first")
    with pytest.raises(FileNotFoundError):
        read_info(tmp_path / "nowhere")


def test_records_round_trip(tmp_path):
    eps = load_lerobot(_v3(tmp_path / "ds"), CMAP)
    for e in eps:                                        # frames come back in order, timestamps increasing
        assert np.all(np.diff(e.observations["timestamp"]) > 0)
    write_episodes(tmp_path / "rs", eps, converter="modo_sim.real.lerobot")
    back = read_episodes(tmp_path / "rs")
    assert [b.meta() for b in back] == [e.meta() for e in eps]


def test_loaded_records_pass_the_quality_checks(tmp_path):
    from modo_sim.real import quality

    eps = load_lerobot(_v3(tmp_path), CMAP)
    assert all(r.ok for r in quality.check_episodes(eps))     # timestamps and frame_index are consistent
    eps[0].observations["timestamp"][3] = eps[0].observations["timestamp"][2]
    assert not quality.check_episode(eps[0]).ok
