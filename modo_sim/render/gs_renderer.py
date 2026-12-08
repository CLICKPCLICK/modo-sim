# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Rendering abstractions and 3D Gaussian Splatting (3DGS) backend stubs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from modo_sim.physics.mujoco_backend import MujocoBackend, PoseDict


class BaseRenderer(ABC):
    """Abstract rendering interface decoupling physics state from visual backends."""

    @abstractmethod
    def render(
        self,
        poses: PoseDict,
        width: int = 128,
        height: int = 128,
        camera: str = "top_cam",
    ) -> np.ndarray:
        """Render an ``(height, width, 3)`` uint8 RGB observation given scene poses."""

    def update_scene(self, poses: PoseDict) -> None:
        """Hook called prior to rendering to synchronize dynamic rigid-body poses."""

    def close(self) -> None:
        """Release any renderer-owned GPU/OpenGL resources."""


class MuJoCoRenderer(BaseRenderer):
    """CPU/OpenGL rasterization renderer backed by ``MujocoBackend``."""

    def __init__(self, backend: MujocoBackend) -> None:
        self.backend = backend

    def render(
        self,
        poses: PoseDict,
        width: int = 128,
        height: int = 128,
        camera: str = "top_cam",
    ) -> np.ndarray:
        # MuJoCo reads poses directly from MjData, while update_scene validates the contract.
        self.update_scene(poses)
        return self.backend.render_rgb(width=width, height=height, camera=camera)


class GaussianSplatRenderer(BaseRenderer):
    """Phase-2 3D Gaussian Splatting (3DGS) renderer stub.

    Designed to bind canonical per-object 3D Gaussian clouds directly to the
    SE(3) ``poses`` dictionary emitted by ``MujocoBackend.get_object_poses()``
    (mapping ``"pusher"`` and ``"t_block"`` to ``position (3,)`` and
    ``quaternion (4,)`` in ``[w, x, y, z]`` order).
    """

    def __init__(
        self,
        scene_path: str | Path | None = None,
        device: str = "cpu",
        sh_degree: int = 3,
        camera_intrinsics: dict[str, Any] | None = None,
    ) -> None:
        self.scene_path = Path(scene_path) if scene_path is not None else None
        self.device = device
        self.sh_degree = int(sh_degree)
        self.camera_intrinsics = dict(camera_intrinsics) if camera_intrinsics is not None else {}
        self._body_gaussian_masks: dict[str, np.ndarray] = {}
        self._latest_poses: PoseDict = {}

    def bind_body_gaussians(self, body_name: str, gaussian_indices: np.ndarray) -> None:
        """Register canonical Gaussian indices controlled by ``body_name``'s SE(3) pose."""
        self._body_gaussian_masks[body_name] = np.asarray(gaussian_indices, dtype=np.int64)

    def update_scene(self, poses: PoseDict) -> None:
        """Validate and cache latest rigid-body poses before splat rasterization."""
        for body_name, pose in poses.items():
            pos = np.asarray(pose["position"])
            quat = np.asarray(pose["quaternion"])
            if pos.shape != (3,) or quat.shape != (4,):
                raise ValueError(
                    f"Invalid pose shape for body '{body_name}': "
                    f"expected position (3,) and quaternion (4,), got {pos.shape} and {quat.shape}."
                )
        self._latest_poses = {
            name: {
                "position": np.array(pose["position"], copy=True),
                "quaternion": np.array(pose["quaternion"], copy=True),
            }
            for name, pose in poses.items()
        }

    def render(
        self,
        poses: PoseDict,
        width: int = 128,
        height: int = 128,
        camera: str = "top_cam",
    ) -> np.ndarray:
        self.update_scene(poses)
        raise NotImplementedError(
            "GaussianSplatRenderer is a Phase-2 3DGS stub. "
            "Bind a trained .ply splat scene and gsplat/diff-gaussian-rasterization "
            "kernel to render photorealistic frames from get_object_poses()."
        )


def create_renderer(
    render_backend: str = "mujoco",
    backend: MujocoBackend | None = None,
    **kwargs: Any,
) -> BaseRenderer:
    """Instantiate a renderer matching ``render_backend`` (``'mujoco'`` or ``'3dgs'``)."""
    key = render_backend.lower().strip()
    if key == "mujoco":
        if backend is None:
            raise ValueError("MuJoCoRenderer requires an active MujocoBackend instance.")
        return MuJoCoRenderer(backend=backend)
    if key == "3dgs":
        return GaussianSplatRenderer(**kwargs)
    raise ValueError(f"Unsupported render_backend: {render_backend!r}. Expected 'mujoco' or '3dgs'.")
