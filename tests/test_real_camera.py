# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Camera model for pixel world models (issue #465): determinism, statistics, fit, wrapper, benchmark option, script."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2", reason='the camera model needs OpenCV: pip install "modo-sim[camera]"')

from modo_sim.real import camera as cm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import camera_model as cms  # noqa: E402

CAM = cm.CameraModel(gain=0.9, offset=10.0, blur_px=3, blur_angle_deg=20.0, noise_sigma=5.0, jpeg_quality=50)


@pytest.fixture(scope="module")
def renders():
    return cms.clean_renders(12)


def test_deterministic_per_seed(renders):
    f = np.stack(renders[:3])
    a, b = CAM.apply_frames(f, 7), CAM.apply_frames(f, 7)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, CAM.apply_frames(f, 8))
    assert a.dtype == np.uint8 and a.shape == f.shape
    np.testing.assert_array_equal(cm.CameraModel().apply_frames(f, 3), f)        # the default camera is no camera


def test_statistics_respond_to_each_effect():
    rng = np.random.default_rng(0)
    flat = np.full((128, 128, 3), 120, np.uint8)
    noisy = cm.CameraModel(noise_sigma=8.0).apply(flat, rng)
    assert cm.noise_level(noisy) == pytest.approx(8.0, rel=0.15)    # per-channel noise, the model's unit
    edges = np.zeros((128, 128, 3), np.uint8)
    edges[:, ::6] = 255
    assert cm.sharpness(cm.CameraModel(blur_px=5).apply(edges, rng)) < 0.5 * cm.sharpness(edges)
    grad = np.tile(np.linspace(0, 255, 128, dtype=np.uint8)[None, :, None], (128, 1, 3))
    grad = grad + rng.integers(0, 40, grad.shape).astype(np.uint8)
    assert cm.blockiness(cm.CameraModel(jpeg_quality=10).apply(grad, rng)) > cm.blockiness(grad) + 0.5
    with pytest.raises(ValueError):
        cm.CameraModel(jpeg_quality=0)


def test_fit_recovers_a_known_camera(renders):
    real = [CAM.apply(f, np.random.default_rng(i)) for i, f in enumerate(renders[6:])]
    r = cm.fit(real, renders[:6])
    m = r["model"]
    assert m.gain == pytest.approx(CAM.gain, abs=0.1) and m.offset == pytest.approx(CAM.offset, abs=10)
    assert abs(m.blur_px - CAM.blur_px) <= 1
    assert m.noise_sigma == pytest.approx(CAM.noise_sigma, abs=2.0)
    assert m.jpeg_quality is not None and abs(m.jpeg_quality - CAM.jpeg_quality) <= 20
    for k in ("noise", "coarse_sharpness"):           # statistics the fit matches (blur direction is not fitted)
        assert r["fitted"][k] == pytest.approx(r["real"][k], rel=0.3)


class _Recorder:
    name, context, privileged = "rec", 2, False

    def reset(self, frames, actions, states=None):
        self.frames = frames
        return np.zeros((2, 6))

    def step(self, action):
        return np.zeros(6)


def test_world_model_wrapper(renders):
    inner = _Recorder()
    wm = cm.CameraWorldModel(inner, CAM)
    f = np.stack(renders[:2])
    wm.reset(f, np.zeros((1, 2)))
    first = inner.frames.copy()
    assert not np.array_equal(first, f) and wm.name == "rec+camera" and wm.context == 2
    wm.reset(f, np.zeros((1, 2)))
    np.testing.assert_array_equal(inner.frames, first)                           # same start, same frames
    assert wm.step(np.zeros(2)).shape == (6,)


def test_benchmark_option_records_the_camera():
    from modo_sim.bench.fidelity import run_benchmark

    plain = run_benchmark("oracle", expert_eps=[0.0], seeds=2, horizon=8, bootstrap=0, verbose=False)
    cam = run_benchmark("oracle", expert_eps=[0.0], seeds=2, horizon=8, bootstrap=0, verbose=False,
                        camera=CAM.to_dict())
    assert cam["summary"]["world_model"] == plain["summary"]["world_model"] + "+camera"
    assert cam["summary"]["camera"] == CAM.to_dict() and "camera" not in plain["summary"]
    # the oracle reads true states, not frames: its scores do not change
    assert [r["wm_final_coverage_per_seed"] for r in cam["policies"]] == \
        [r["wm_final_coverage_per_seed"] for r in plain["policies"]]


def test_script_fit_and_preview(tmp_path, renders):
    import cv2

    d = tmp_path / "frames"
    d.mkdir()
    for i, f in enumerate(renders[6:]):
        big = cv2.resize(CAM.apply(f, np.random.default_rng(i)), (256, 192))   # a non-square real frame
        cv2.imwrite(str(d / f"{i:03d}.png"), big[..., ::-1])
    out = tmp_path / "camera.json"
    assert cms.main(["fit", "--frames", str(d), "--clean-seeds", "6", "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc["frames"] == 6 and set(doc["model"]) == set(CAM.to_dict())
    png = tmp_path / "p.png"
    assert cms.main(["preview", "--camera", str(out), "--out", str(png)]) == 0
    a = cv2.imread(str(png))
    assert cms.main(["preview", "--camera", str(out), "--out", str(png)]) == 0
    np.testing.assert_array_equal(a, cv2.imread(str(png)))
    assert a.shape == (28 + 128 * 3, 128 * 6 + 8, 3)


def test_missing_opencv_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ImportError, match=r"modo-sim\[camera\]"):
        cm.motion_kernel(3, 0.0)
