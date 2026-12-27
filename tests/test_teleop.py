# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""examples/teleop.py: the saving path driven by scripted input events, headless (issue #167)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from modo_sim.data import episode_files, load_episode, verify_manifest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("teleop", ROOT / "examples" / "teleop.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)


def test_key_and_mouse_mapping():
    np.testing.assert_allclose(tp.keys_to_action({"right"}), [1, 0])
    np.testing.assert_allclose(tp.keys_to_action({"w", "d"}), np.array([1, 1]) / np.sqrt(2), rtol=1e-6)
    np.testing.assert_allclose(tp.keys_to_action({"shift+left"}), [-0.5, 0])
    assert tp.keys_to_action({"x"}) is None and tp.keys_to_action(set()) is None
    np.testing.assert_allclose(tp.pixel_to_world(63.5, 63.5, 128), [0, 0], atol=1e-12)
    right, up = tp.pixel_to_world(127, 63.5, 128), tp.pixel_to_world(63.5, 0, 128)
    assert right[0] > 0.3 and abs(right[1]) < 1e-12 and up[1] > 0.3          # image right = +x, image top = +y
    np.testing.assert_allclose(tp.mouse_to_action([0.1, 0.0], [0.0, 0.0]), [1, 0])
    np.testing.assert_allclose(tp.mouse_to_action([0.01, -0.005], [0.0, 0.0]), [0.5, -0.25])


def test_mouse_mapping_matches_the_camera():
    """A pixel the pusher occupies in the rendered frame maps back close to the pusher's position."""
    rec = tp.TeleopRecorder(Path("unused"), first_seed=500000)
    frame, (px, py) = rec.obs["rgb"].astype(int), rec.pusher_xy
    red = (frame[..., 0] > 180) & (frame[..., 1] < 120) & (frame[..., 2] < 120)
    v, u = np.nonzero(red)
    est = tp.pixel_to_world(u.mean(), v.mean(), frame.shape[0])
    assert np.linalg.norm(est - [px, py]) < 0.02
    rec.env.close()


def _scripted_window(rec, episodes=2):
    """A TeleopWindow without a display: only its event handlers and tick are used."""
    w = tp.TeleopWindow.__new__(tp.TeleopWindow)
    w.rec, w.episodes, w.discard_unfinished = rec, episodes, False
    w.pressed, w.mouse, w.size, w.done = set(), None, rec.obs["rgb"].shape[0], False
    w.ax = object()
    w.timer = SimpleNamespace(stop=lambda: None)
    w.im = SimpleNamespace(set_data=lambda x: None)
    w.fig = SimpleNamespace(canvas=SimpleNamespace(draw_idle=lambda: None))
    w._title = lambda: None
    return w


def test_scripted_events_are_saved_in_the_dataset_format(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    rec = tp.TeleopRecorder(tmp_path, first_seed=500000, max_steps=50)
    w = _scripted_window(rec)
    monkeypatch.setattr("matplotlib.pyplot.close", lambda *a: None)
    key = lambda k: SimpleNamespace(key=k)  # noqa: E731
    w._key_down(key("right"))
    for _ in range(5):
        w._tick()
    w._key_up(key("right"))
    w._tick()                                              # no input: no step is recorded
    w._mouse(SimpleNamespace(button=1, inaxes=w.ax, xdata=10.0, ydata=10.0))
    for _ in range(3):
        w._tick()
    w._mouse_up(None)
    w._key_down(key("enter"))                              # save, next seed
    w._key_down(key("up"))
    w._tick()
    w._key_up(key("up"))
    w._key_down(key("backspace"))                          # discard: restart seed 500001
    w._key_down(key("down"))
    w._tick()
    w._tick()
    w._key_down(key("escape"))                             # stop: the unfinished episode is saved too
    files = episode_files(tmp_path)
    assert [f.name for f in files] == ["episode_500000.npz", "episode_500001.npz"]
    ep = load_episode(files[0])
    assert set(ep) == {"rgb", "state", "action", "reward", "coverage", "success", "seed", "source"}
    assert ep["action"].shape == (8, 2) and ep["state"].shape == (9, 11) and ep["rgb"].shape == (9, 128, 128, 3)
    np.testing.assert_allclose(ep["action"][:5], [[1, 0]] * 5)
    assert np.all(ep["action"][5:, 0] < 0) and np.all(ep["action"][5:, 1] > 0)   # towards the top-left pixel
    assert int(ep["seed"]) == 500000 and str(ep["source"]) == "teleop"
    second = load_episode(files[1])
    assert second["action"].shape == (2, 2) and np.allclose(second["action"], [[0, -1]] * 2)
    assert verify_manifest(tmp_path) == []


def test_finished_episode_saves_itself(tmp_path):
    rec = tp.TeleopRecorder(tmp_path, first_seed=500000, max_steps=3)
    done = [rec.step(np.array([0.0, 1.0])) for _ in range(3)]
    assert done == [False, False, True]
    path = rec.save()
    assert path == tmp_path / "chunk_500" / "episode_500000.npz" and rec.seed == 500001
    rec.close()
    assert len(load_episode(path)["action"]) == 3
