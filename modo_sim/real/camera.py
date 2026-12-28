# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A camera model for pixel world models: exposure, motion blur, sensor noise and JPEG artefacts (issue #465).

Pixel world models are scored on clean renders, but real cameras are not clean. :class:`CameraModel` turns a clean
render into what a real camera might give, in this order: exposure (``out = gain * in + offset``), motion blur
(a line kernel of ``blur_px`` pixels at ``blur_angle_deg``), Gaussian sensor noise (``noise_sigma`` grey levels)
and JPEG compression at ``jpeg_quality`` (None: none). :meth:`CameraModel.apply_frames` is deterministic for a
given seed.

:func:`fit` estimates the parameters from real frames by matching image statistics between the real frames and
clean Modo renders: brightness and contrast for exposure, Laplacian sharpness for blur, Immerkaer's noise estimate
for noise, 8x8 blockiness for JPEG quality and sharpness at half resolution to tell blur from noise (blur, noise and
quality are searched together on a grid, since each changes several of these statistics). The real and rendered frames show different scenes, so the statistics, not the
pictures, are matched.

:class:`CameraWorldModel` wraps any world model so that the frames it receives at ``reset`` pass through the camera
first (seeded by the frames themselves, so each start state always gets the same augmentation). The Fidelity
Benchmark uses it with ``run_benchmark(..., camera=model.to_dict())`` or ``modo-eval --camera camera.json``.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

def _cv2() -> Any:
    """OpenCV, imported when needed so the core install does not need it."""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError('the camera model needs OpenCV: pip install "modo-sim[camera]"') from exc
    return cv2


_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)


@dataclass(frozen=True)
class CameraModel:
    gain: float = 1.0
    offset: float = 0.0
    blur_px: int = 0
    blur_angle_deg: float = 0.0
    noise_sigma: float = 0.0
    jpeg_quality: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.gain <= 0 or self.blur_px < 0 or self.noise_sigma < 0:
            raise ValueError(f"invalid camera model {self}")
        if self.jpeg_quality is not None and not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in 1..100 or None")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CameraModel:
        q = d.get("jpeg_quality")
        return cls(gain=float(d.get("gain", 1.0)), offset=float(d.get("offset", 0.0)),
                   blur_px=int(d.get("blur_px", 0)), blur_angle_deg=float(d.get("blur_angle_deg", 0.0)),
                   noise_sigma=float(d.get("noise_sigma", 0.0)), jpeg_quality=None if q is None else int(q),
                   seed=int(d.get("seed", 0)))

    def apply(self, frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One (H, W, 3) uint8 frame through the camera."""
        cv2 = _cv2()

        img = np.asarray(frame, np.float32)
        if self.gain != 1.0 or self.offset != 0.0:
            img = img * self.gain + self.offset
        if self.blur_px > 1:
            img = cv2.filter2D(img, -1, motion_kernel(self.blur_px, self.blur_angle_deg),
                               borderType=cv2.BORDER_REFLECT)
        if self.noise_sigma > 0:
            img = img + np.asarray(rng.normal(0.0, self.noise_sigma, img.shape), np.float32)
        out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        if self.jpeg_quality is not None:
            ok, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(self.jpeg_quality)])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is None:
                raise RuntimeError("JPEG decoding failed")
            out = np.asarray(dec[..., ::-1], np.uint8).copy()
        return out

    def apply_frames(self, frames: np.ndarray, seed: int) -> np.ndarray:
        """(K, H, W, 3) uint8 frames through the camera; the same ``seed`` gives the same result."""
        rng = np.random.default_rng([int(self.seed), int(seed)])
        return np.stack([self.apply(f, rng) for f in np.asarray(frames)])


def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    """A normalised line kernel ``length`` pixels long at ``angle_deg``."""
    cv2 = _cv2()

    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((length - 1) / 2.0, (length - 1) / 2.0), float(angle_deg), 1.0)
    w = np.asarray(cv2.warpAffine(k, rot, (length, length)), np.float32)
    return w / max(float(w.sum()), 1e-12)


def frame_seed(frames: np.ndarray) -> int:
    """A seed taken from the frames' bytes: the same start state always gets the same augmentation."""
    return int.from_bytes(hashlib.sha256(np.ascontiguousarray(frames).tobytes()).digest()[:8], "little")


# ------------------------------------------------------------------------------------------------ statistics
def _gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, np.float64)
    return a @ np.array([0.299, 0.587, 0.114]) if a.ndim == 3 else a


def noise_level(img: np.ndarray) -> float:
    """Immerkaer's fast noise estimate of one image: the standard deviation of per-channel noise in grey levels
    (averaged over colour channels), the unit of ``CameraModel.noise_sigma``."""
    cv2 = _cv2()

    a = np.asarray(img, np.float64)
    chans = [a[..., c] for c in range(a.shape[2])] if a.ndim == 3 else [a]
    out = []
    for g in chans:
        h, w = g.shape
        conv = cv2.filter2D(g, -1, _NOISE_KERNEL, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
        out.append(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))
    return float(np.mean(out))


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian of the grey image."""
    cv2 = _cv2()

    return float(cv2.Laplacian(_gray(img), cv2.CV_64F).var())


def blockiness(img: np.ndarray) -> float:
    """Mean grey-level jump across 8-pixel block borders minus the mean jump elsewhere (JPEG's 8x8 grid)."""
    g = _gray(img)
    dx, dy = np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0))
    bx = np.zeros(dx.shape[1], bool)
    bx[7::8] = True
    by = np.zeros(dy.shape[0], bool)
    by[7::8] = True
    border = np.r_[dx[:, bx].ravel(), dy[by, :].ravel()]
    inner = np.r_[dx[:, ~bx].ravel(), dy[~by, :].ravel()]
    return float(border.mean() - inner.mean())


def coarse_sharpness(img: np.ndarray) -> float:
    """Sharpness at half resolution: blur lowers it, pixel noise mostly does not (it averages out)."""
    cv2 = _cv2()

    g = _gray(img)
    return sharpness(cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA))


def frame_stats(frames: Sequence[np.ndarray]) -> dict[str, float]:
    """Median statistics over frames: brightness, contrast, sharpness (full and half resolution), noise,
    blockiness."""
    g = [_gray(f) for f in frames]
    return {"brightness": float(np.median([x.mean() for x in g])), "contrast": float(np.median([x.std() for x in g])),
            "sharpness": float(np.median([sharpness(f) for f in frames])),
            "coarse_sharpness": float(np.median([coarse_sharpness(f) for f in frames])),
            "noise": float(np.median([noise_level(f) for f in frames])),
            "blockiness": float(np.median([blockiness(f) for f in frames]))}


def fit(real: Sequence[np.ndarray], clean: Sequence[np.ndarray], blur_grid: Sequence[int] = (0, 2, 3, 4, 5, 6, 8),
        noise_grid: Sequence[float] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0),
        quality_grid: Sequence[int | None] = (None, 95, 85, 75, 65, 50, 40, 30, 20),
        angle_grid: Sequence[float] = (0.0,), seed: int = 0) -> dict:
    """Camera parameters for which clean renders get the statistics of real frames (same size as the renders).

    Exposure matches brightness and contrast. Blur, noise and JPEG quality all change sharpness, the noise estimate
    and blockiness, so they are chosen together: the grid point whose augmented renders are closest to the real frames
    in those statistics and in sharpness at half resolution. The blur's direction is not fitted by default
    (``angle_grid=(0.0,)``): with few frames it trades off against the other parameters and overfits. (relative differences, summed in squares). Returns ``{"model", "real", "clean",
    "fitted"}`` with the statistics of the real frames, the clean renders and the renders through the fitted camera.
    """
    rs, cs = frame_stats(real), frame_stats(clean)
    gain = rs["contrast"] / max(cs["contrast"], 1e-9)
    offset = rs["brightness"] - gain * cs["brightness"]
    base = CameraModel(gain=gain, offset=offset, seed=seed)

    def stats(m: CameraModel) -> dict[str, float]:
        return frame_stats([m.apply(f, np.random.default_rng([seed, i])) for i, f in enumerate(clean)])

    def cost(st: dict[str, float]) -> float:
        c = 0.0
        for k, floor in (("sharpness", 1.0), ("coarse_sharpness", 1.0), ("noise", 0.5), ("blockiness", 0.2)):
            c += ((st[k] - rs[k]) / max(abs(rs[k]), floor)) ** 2
        return c

    best: tuple[float, CameraModel] | None = None
    for b in blur_grid:
        for ang in (angle_grid if b > 1 else (0.0,)):       # a blur's direction matters only when there is one
            for n in noise_grid:
                for q in quality_grid:
                    m = CameraModel(**{**base.to_dict(), "blur_px": int(b), "blur_angle_deg": float(ang),
                                       "noise_sigma": float(n), "jpeg_quality": q})
                    c = cost(stats(m))
                    if best is None or c < best[0]:
                        best = (c, m)
    assert best is not None
    return {"model": best[1], "real": rs, "clean": cs, "fitted": stats(best[1]), "cost": best[0]}


# ------------------------------------------------------------------------------------------------ world models
class CameraWorldModel:
    """A world model that sees its context frames through a camera model; everything else is the inner model's."""

    def __init__(self, inner: Any, camera: CameraModel) -> None:
        self.inner, self.camera = inner, camera
        self.name = f"{inner.name}+camera"
        self.context = inner.context
        self.privileged = getattr(inner, "privileged", False)

    def __getattr__(self, name: str) -> Any:
        if name in ("inner", "camera", "__setstate__", "__getstate__"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def _frames(self, frames: np.ndarray) -> np.ndarray:
        f = np.asarray(frames)
        return self.camera.apply_frames(f, frame_seed(f))

    def reset(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        return self.inner.reset(self._frames(frames), actions, states)

    def reset_batch(self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None = None) -> np.ndarray:
        f = np.asarray(frames)
        return self.inner.reset_batch(np.stack([self._frames(x) for x in f]), actions, states)

    def step(self, action: np.ndarray) -> np.ndarray:
        return self.inner.step(action)

    def step_batch(self, actions: np.ndarray) -> np.ndarray:
        return self.inner.step_batch(actions)
