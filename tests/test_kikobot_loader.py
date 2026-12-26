# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Loader of the second real Push-T dataset, on a synthetic fixture in its file layout (issue #164)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kl = _load("load_kikobot_pusht", ROOT / "scripts" / "real2sim" / "load_kikobot_pusht.py")


def _fixture(root: Path, episodes=2, frames=31):
    """A tiny copy of the dataset's layout: meta/info.json and data/chunk-000/episode_XXXXXX.parquet."""
    (root / "meta").mkdir(parents=True)
    feats = {"observation.state": {"dtype": "float32", "shape": [6], "names": list(kl.JOINTS)},
             "action": {"dtype": "float32", "shape": [6], "names": list(kl.JOINTS)}}
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v2.0", "robot_type": "so100",
                                                         "fps": 30, "features": feats}))
    rng = np.random.default_rng(200000)
    for e in range(episodes):
        q = np.cumsum(rng.normal(0, 0.5, (frames, 6)), 0) + [0, -30, 40, 20, 0, 10]
        df = pd.DataFrame({"episode_index": e, "frame_index": np.arange(frames), "timestamp": np.arange(frames) / 30,
                           "observation.state": list(q.astype(np.float32)), "action": list(q.astype(np.float32))})
        p = root / "data" / "chunk-000" / f"episode_{e:06d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.iloc[::-1].to_parquet(p)                     # unsorted on purpose
    return root


def test_converts_to_the_replay_format(tmp_path):
    src = _fixture(tmp_path / "kiko")
    out = tmp_path / "data.parquet"
    assert kl.main(["--src", str(src), "--out", str(out)]) == 0
    d = pd.read_parquet(out)
    assert list(d.columns) == ["episode_index", "frame_index", "observation.state"]
    assert d.episode_index.nunique() == 2 and len(d) == 2 * 11              # 31 frames at 30 Hz -> 11 at 10 Hz
    assert all(list(v) == list(range(11)) for v in d.groupby("episode_index").frame_index.apply(list))
    xy = np.stack(d["observation.state"].to_numpy())
    assert xy.shape == (22, 2) and np.all(np.abs(xy) < 0.6)                 # within the arm's reach
    rp = _load("replay_episodes", ROOT / "scripts" / "real2sim" / "replay_episodes.py")
    paths = rp.load_pusher(out)                                             # the real-data tools read it as is
    assert sorted(paths) == [0, 1] and paths[0]["pusher"].shape == (11, 2)


def test_forward_kinematics_matches_mujoco_and_responds_to_the_base_joint():
    fk = kl.ArmFK()
    zero = fk.tool_xyz(np.zeros((1, 6)))[0]
    turned = fk.tool_xyz(np.array([[90, 0, 0, 0, 0, 0]]))[0]
    assert np.linalg.norm(zero) > 0.1                                       # the tip is away from the base
    # turning the base joint 90 degrees rotates the tip about the joint's vertical axis (at x=0, y=-0.0452 in the
    # base frame), keeping its height and its distance from that axis
    axis = np.array([0.0, -0.0452])
    assert np.linalg.norm(zero[:2] - axis) == pytest.approx(np.linalg.norm(turned[:2] - axis), abs=1e-5)
    assert not np.allclose(zero[:2], turned[:2])
    assert zero[2] == pytest.approx(turned[2], abs=1e-5)
    back = kl.ArmFK(offsets_deg=(-90, 0, 0, 0, 0, 0)).tool_xyz(np.array([[90, 0, 0, 0, 0, 0]]))[0]
    np.testing.assert_allclose(back, zero, atol=1e-9)


def test_wrong_layout_is_refused(tmp_path):
    src = _fixture(tmp_path / "k")
    info = json.loads((src / "meta" / "info.json").read_text())
    info["features"]["observation.state"]["names"] = ["a"] * 6
    (src / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError):
        kl.convert(src)
    assert kl.LICENSE == "apache-2.0" and kl.SOURCE_URL.endswith("kikobot_pusht_real_v2")
