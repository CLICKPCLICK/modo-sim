# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""LeRobot export for every pushing task, with a round trip (issue #159)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lerobot")
pytest.importorskip("av")
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from modo_sim.integrations.lerobot import ENV_STATE_NAMES, STATE_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("export_lerobot", ROOT / "scripts" / "export_lerobot.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)


def _episodes(d: Path, env_id="ModoPushT-v0", n=2, T=4):
    """Tiny episodes recorded locally by the real generator (no download)."""
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--env-id", env_id,
                        "--policy", "random", "--episodes", str(n), "--first-seed", "500000", "--max-steps", str(T),
                        "--workers", "1", "--out", str(d)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    return sorted(d.glob("chunk_*/episode_*.npz"))


@pytest.mark.parametrize("env_id", ["ModoPushU-v0", "ModoPushTGoal-v0", "ModoArmPushT-v0", "ModoPushTPatches-v0"])
def test_round_trip(tmp_path, env_id):
    paths = _episodes(tmp_path / "src", env_id)
    ex.export(paths, f"local/modo-{env_id.lower()}", tmp_path / "out", env_id)
    ds = LeRobotDataset(f"local/modo-{env_id.lower()}", root=tmp_path / "out")
    assert ds.num_episodes == 2 and ds.num_frames == 8
    assert ds.meta.robot_type == ("so100_arm_pusher" if env_id == "ModoArmPushT-v0" else "modo_pusher")
    ep = np.load(paths[0])
    np.testing.assert_allclose(ds[0]["observation.environment_state"].numpy(), ep["state"][0], atol=1e-6)
    item = ds[0]
    assert tuple(item["observation.state"].shape) == (len(STATE_NAMES),)
    assert tuple(item["observation.environment_state"].shape) == (len(ENV_STATE_NAMES),)
    assert tuple(item["action"].shape) == (2,) and item["task"] == ex.TASKS[env_id]
    assert ("observation.goal" in item) == (env_id == "ModoPushTGoal-v0")
    if env_id == "ModoPushTGoal-v0":
        from modo_sim.bench.protocol import episode_target

        np.testing.assert_allclose(item["observation.goal"].numpy(), episode_target(env_id, 500000), atol=1e-6)


def test_every_pushing_task_has_a_description_and_bad_ids_fail(tmp_path):
    from modo_sim.cli import ENV_IDS

    assert set(ENV_IDS) <= set(ex.TASKS)
    with pytest.raises(ValueError):
        ex.export(_episodes(tmp_path / "s"), "local/x", tmp_path / "o", "ModoPickPlace-v1")
