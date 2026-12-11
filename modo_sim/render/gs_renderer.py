# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Rendering backends: MuJoCo rasterization and a rigid-body 3D Gaussian Splatting (3DGS) renderer.

The 3DGS renderer keeps one canonical Gaussian cloud per rigid body (``"pusher"``, ``"t_block"``,
plus static bodies) in that body's own frame. Each frame it moves every cloud with the SE(3) pose
from ``MujocoBackend.get_object_poses()``:

    mean_world  = R_body @ mean_body + t_body
    Sigma_world = R_body @ (R_g S S^T R_g^T) @ R_body^T      (R_g, S: the Gaussian's own rotation, scale)

then projects with the EWA approximation (Zwicker et al. 2002, as in Kerbl et al. 2023),
Sigma_2d = J W Sigma_world W^T J^T (+0.3 px^2 low-pass), and alpha-composites front to back.
It is a pure PyTorch reference rasterizer: correct and CPU-friendly at 128x128 for a few thousand
Gaussians, not a CUDA kernel. A trained scene can be loaded from a standard 3DGS ``.ply``
(x, y, z, f_dc_*, opacity, scale_*, rot_*) with an extra integer ``body`` field naming the rigid
body that owns each Gaussian; without one, a procedural scene is built from the MuJoCo model's
geoms (see ``procedural_scene``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from modo_sim.physics.mujoco_backend import MujocoBackend, PoseDict

SH_C0 = 0.28209479177387814  # zeroth spherical-harmonic constant (colour = 0.5 + SH_C0 * f_dc)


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


# ----------------------------------------------------------------------------------- quaternions
def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """``[w, x, y, z]`` quaternion(s) (..., 4) -> rotation matrices (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


# ----------------------------------------------------------------------------------- scene
@dataclass
class GaussianScene:
    """Canonical Gaussians, each in the frame of the rigid body that owns it."""

    means: np.ndarray       # (N, 3) metres, body frame
    scales: np.ndarray      # (N, 3) metres (standard deviations along the Gaussian's axes)
    quats: np.ndarray       # (N, 4) [w, x, y, z], body frame
    colors: np.ndarray      # (N, 3) RGB in [0, 1]
    opacities: np.ndarray   # (N,) in (0, 1)
    body: np.ndarray        # (N,) int index into body_names
    body_names: list[str]
    static_poses: dict[str, tuple[np.ndarray, np.ndarray]]  # body -> (position, quaternion) if fixed
    background: np.ndarray  # (3,) RGB in [0, 1]

    def __len__(self) -> int:
        return len(self.means)


def _box_top_samples(half: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    nx, ny = max(2, int(np.ceil(2 * half[0] / spacing))), max(2, int(np.ceil(2 * half[1] / spacing)))
    xs = (np.arange(nx) + 0.5) / nx * 2 * half[0] - half[0]
    ys = (np.arange(ny) + 0.5) / ny * 2 * half[1] - half[1]
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, half[2])], -1)
    sc = np.tile([2 * half[0] / nx * 0.6, 2 * half[1] / ny * 0.6, max(half[2] * 0.15, 1e-4)], (len(pts), 1))
    return pts, sc


def _disc_top_samples(radius: float, half_h: float, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    n = max(2, int(np.ceil(2 * radius / spacing)))
    xs = (np.arange(n) + 0.5) / n * 2 * radius - radius
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    keep = gx ** 2 + gy ** 2 <= radius ** 2
    pts = np.stack([gx[keep], gy[keep], np.full(keep.sum(), half_h)], -1)
    s = 2 * radius / n * 0.6
    return pts, np.tile([s, s, max(half_h * 0.15, 1e-4)], (len(pts), 1))


def procedural_scene(backend: MujocoBackend, spacing: float = 0.006) -> GaussianScene:
    """Build a Gaussian cloud from the MuJoCo model: Gaussians tile the top face of every visible
    box and cylinder geom (the camera looks straight down), coloured from the geom's material.
    The table top becomes the background colour."""
    import mujoco

    m = backend.model
    mujoco.mj_forward(m, backend.data)
    means, scales, quats, colors, opac, bodies = [], [], [], [], [], []
    body_names: list[str] = []
    background = np.array([0.92, 0.94, 0.97])  # the lit table texture, as MuJoCo shows it
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        if name == "table_top":
            continue
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        size = m.geom_size[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            pts, sc = _box_top_samples(size, spacing)
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            pts, sc = _disc_top_samples(size[0], size[1], spacing * 0.6)
        else:
            continue
        pts = pts @ quat_to_rotmat(m.geom_quat[g]).T + m.geom_pos[g]  # geom frame -> body frame
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "world"
        if bname not in body_names:
            body_names.append(bname)
        means.append(pts)
        scales.append(sc)
        quats.append(np.tile(m.geom_quat[g], (len(pts), 1)))  # Gaussians stay aligned with their geom
        colors.append(np.tile(np.asarray(rgba[:3], float), (len(pts), 1)))
        opac.append(np.full(len(pts), float(np.clip(rgba[3], 0.05, 0.99))))
        bodies.append(np.full(len(pts), body_names.index(bname)))
    static = {}
    for bname in body_names:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
        static[bname] = (backend.data.xpos[bid].copy(), backend.data.xquat[bid].copy())
    return GaussianScene(np.concatenate(means), np.concatenate(scales), np.concatenate(quats), np.concatenate(colors),
                         np.concatenate(opac), np.concatenate(bodies).astype(np.int64), body_names, static, background)


# ----------------------------------------------------------------------------------- .ply io
_PLY_FIELDS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
               "rot_0", "rot_1", "rot_2", "rot_3"]


def write_ply(scene: GaussianScene, path: str | Path) -> None:
    """Save in the standard 3DGS layout (log scales, logit opacity, SH-DC colour) + ``body`` int field.
    Body names and static poses go in ``comment`` lines."""
    path = Path(path)
    eps = 1e-6
    op = np.clip(scene.opacities, eps, 1 - eps)
    cols = np.concatenate([
        scene.means, (scene.colors - 0.5) / SH_C0, np.log(op / (1 - op))[:, None], np.log(scene.scales),
        scene.quats], 1).astype(np.float32)
    header = ["ply", "format binary_little_endian 1.0", f"comment modo background {' '.join(map(str, scene.background))}"]
    for name in scene.body_names:
        pos, quat = scene.static_poses[name]
        header.append(f"comment modo body {name} {' '.join(map(str, pos))} {' '.join(map(str, quat))}")
    header += [f"element vertex {len(scene)}"] + [f"property float {f}" for f in _PLY_FIELDS] + ["property int body",
                                                                                                "end_header"]
    rec = np.empty(len(scene), dtype=[(f, "<f4") for f in _PLY_FIELDS] + [("body", "<i4")])
    for i, f in enumerate(_PLY_FIELDS):
        rec[f] = cols[:, i]
    rec["body"] = scene.body
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode())
        fh.write(rec.tobytes())


def read_ply(path: str | Path) -> GaussianScene:
    """Load a scene written by ``write_ply`` (or any binary 3DGS .ply with a ``body`` int field)."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    lines = raw[:end].decode().splitlines()
    n = next(int(ln.split()[-1]) for ln in lines if ln.startswith("element vertex"))
    props = [(ln.split()[2], ln.split()[1]) for ln in lines if ln.startswith("property")]
    dt = [(name, "<f4" if typ == "float" else "<i4") for name, typ in props]
    rec = np.frombuffer(raw[end:], dtype=dt, count=n)
    background, names, static = np.array([0.80, 0.83, 0.86]), [], {}
    for ln in lines:
        p = ln.split()
        if p[:3] == ["comment", "modo", "background"]:
            background = np.array(list(map(float, p[3:6])))
        elif p[:3] == ["comment", "modo", "body"]:
            names.append(p[3])
            v = list(map(float, p[4:11]))
            static[p[3]] = (np.array(v[:3]), np.array(v[3:7]))
    op = 1 / (1 + np.exp(-rec["opacity"].astype(np.float64)))
    return GaussianScene(
        means=np.stack([rec["x"], rec["y"], rec["z"]], -1).astype(np.float64),
        scales=np.exp(np.stack([rec[f"scale_{i}"] for i in range(3)], -1).astype(np.float64)),
        quats=np.stack([rec[f"rot_{i}"] for i in range(4)], -1).astype(np.float64),
        colors=np.clip(0.5 + SH_C0 * np.stack([rec[f"f_dc_{i}"] for i in range(3)], -1), 0, 1).astype(np.float64),
        opacities=op, body=rec["body"].astype(np.int64) if "body" in rec.dtype.names else np.zeros(n, np.int64),
        body_names=names or ["world"], static_poses=static, background=background)


# ----------------------------------------------------------------------------------- renderer
class GaussianSplatRenderer(BaseRenderer):
    """Rigid-body 3D Gaussian Splatting renderer bound to ``get_object_poses()``.

    ``poses`` maps ``"pusher"`` and ``"t_block"`` to ``position (3,)`` and ``quaternion (4,)``
    (``[w, x, y, z]``). Bodies not in ``poses`` keep the static pose stored with the scene.
    """

    def __init__(
        self,
        scene_path: str | Path | None = None,
        device: str = "cpu",
        sh_degree: int = 0,
        camera_intrinsics: dict[str, Any] | None = None,
        backend: MujocoBackend | None = None,
        spacing: float = 0.006,
    ) -> None:
        self.scene_path = Path(scene_path) if scene_path is not None else None
        self.device = device
        self.sh_degree = int(sh_degree)  # only the DC (view-independent) colour is used: the camera is fixed
        self.camera_intrinsics = dict(camera_intrinsics) if camera_intrinsics is not None else {}
        self.spacing = spacing
        self._body_gaussian_masks: dict[str, np.ndarray] = {}
        self._latest_poses: PoseDict = {}
        self.scene: GaussianScene | None = read_ply(self.scene_path) if self.scene_path is not None else None
        self.backend: MujocoBackend | None = None
        if backend is not None:
            self.bind_backend(backend)

    def bind_backend(self, backend: MujocoBackend) -> None:
        """Attach the physics backend: camera parameters and, without a ``.ply``, a procedural scene."""
        self.backend = backend
        if self.scene is None:
            self.scene = procedural_scene(backend, self.spacing)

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

    # -- geometry ----------------------------------------------------------------------------
    def world_gaussians(self, poses: PoseDict) -> tuple[np.ndarray, np.ndarray]:
        """Means (N, 3) and covariances (N, 3, 3) in the world frame for these body poses."""
        sc = self.scene
        assert sc is not None
        R_g = quat_to_rotmat(sc.quats)
        M = R_g * sc.scales[:, None, :]                  # R_g @ diag(s)
        cov_body = M @ np.swapaxes(M, -1, -2)            # R_g S S^T R_g^T
        means = np.empty_like(sc.means)
        covs = np.empty_like(cov_body)
        for b, name in enumerate(sc.body_names):
            sel = sc.body == b
            if name in self._body_gaussian_masks:
                sel = np.zeros(len(sc), bool)
                sel[self._body_gaussian_masks[name]] = True
            if name in poses:
                t, q = np.asarray(poses[name]["position"], float), np.asarray(poses[name]["quaternion"], float)
            else:
                t, q = sc.static_poses.get(name, (np.zeros(3), np.array([1.0, 0, 0, 0])))
            R = quat_to_rotmat(q)
            means[sel] = sc.means[sel] @ R.T + t
            covs[sel] = R @ cov_body[sel] @ R.T
        return means, covs

    def _camera(self, camera: str, width: int, height: int):
        intr = self.camera_intrinsics
        if self.backend is not None and not intr:
            import mujoco

            m, d = self.backend.model, self.backend.data
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if cid < 0:
                raise ValueError(f"Unknown camera {camera!r}.")
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            pos, rot, fovy = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy(), float(m.cam_fovy[cid])
        else:
            pos = np.asarray(intr.get("position", [0.0, 0.0, 0.92]), float)
            rot = np.asarray(intr.get("rotation", np.eye(3)), float)
            fovy = float(intr.get("fovy", 45.0))
        f = 0.5 * height / np.tan(np.deg2rad(fovy) / 2)
        return pos, rot, f

    # -- rasterization -----------------------------------------------------------------------
    def render(
        self,
        poses: PoseDict,
        width: int = 128,
        height: int = 128,
        camera: str = "top_cam",
    ) -> np.ndarray:
        import torch

        self.update_scene(poses)
        if self.scene is None:
            raise RuntimeError("No Gaussian scene: pass scene_path= or a backend (bind_backend) to build one.")
        means, covs = self.world_gaussians(self._latest_poses)
        cam_pos, cam_rot, f = self._camera(camera, width, height)
        # world -> camera (MuJoCo cameras look down their -z axis, +y up, +x right)
        W = cam_rot.T
        pc = (means - cam_pos) @ W.T
        depth = -pc[:, 2]
        keep = depth > 1e-3
        pc, depth, covc = pc[keep], depth[keep], W @ covs[keep] @ W.T
        sc = self.scene
        col, op = sc.colors[keep], sc.opacities[keep]
        cx, cy = width / 2, height / 2
        u = cx + f * pc[:, 0] / depth
        v = cy - f * pc[:, 1] / depth
        # EWA: Jacobian of (x, y, z) -> (u, v) with z = -depth
        J = np.zeros((len(pc), 2, 3))
        J[:, 0, 0] = f / depth
        J[:, 0, 2] = f * pc[:, 0] / depth ** 2
        J[:, 1, 1] = -f / depth
        J[:, 1, 2] = -f * pc[:, 1] / depth ** 2
        cov2 = J @ covc @ np.swapaxes(J, -1, -2) + 0.3 * np.eye(2)
        a, b, c = cov2[:, 0, 0], cov2[:, 0, 1], cov2[:, 1, 1]
        det = a * c - b * b
        conic = np.stack([c / det, -b / det, a / det], -1)
        lam = 0.5 * (a + c) + np.sqrt(np.maximum(0.25 * (a - c) ** 2 + b * b, 0))
        radius = np.ceil(3 * np.sqrt(lam))
        order = np.argsort(depth)  # front to back
        u, v, conic, op, col, radius = u[order], v[order], conic[order], op[order], col[order], radius[order]
        dev = torch.device(self.device)
        img = torch.tensor(np.broadcast_to(sc.background, (height, width, 3)).copy(), dtype=torch.float32, device=dev)
        tile = 16
        for y0 in range(0, height, tile):
            for x0 in range(0, width, tile):
                y1, x1 = min(y0 + tile, height), min(x0 + tile, width)
                hit = (u + radius >= x0) & (u - radius <= x1) & (v + radius >= y0) & (v - radius <= y1)
                if not hit.any():
                    continue
                idx = np.nonzero(hit)[0]  # already in depth order
                ut = torch.tensor(u[idx], dtype=torch.float32, device=dev)
                vt = torch.tensor(v[idx], dtype=torch.float32, device=dev)
                con = torch.tensor(conic[idx], dtype=torch.float32, device=dev)
                opa = torch.tensor(op[idx], dtype=torch.float32, device=dev)
                rgb = torch.tensor(col[idx], dtype=torch.float32, device=dev)
                ys, xs = torch.meshgrid(torch.arange(y0, y1, device=dev, dtype=torch.float32) + 0.5,
                                        torch.arange(x0, x1, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
                dx = xs.reshape(-1, 1) - ut[None]
                dy = ys.reshape(-1, 1) - vt[None]
                power = -0.5 * (con[:, 0] * dx * dx + 2 * con[:, 1] * dx * dy + con[:, 2] * dy * dy)
                alpha = (opa * torch.exp(power.clamp(max=0))).clamp(max=0.99)
                alpha = torch.where(alpha < 1 / 255, torch.zeros_like(alpha), alpha)
                trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1]], 1), 1)
                w = trans * alpha
                bg = img[y0:y1, x0:x1].reshape(-1, 3)
                img[y0:y1, x0:x1] = (w @ rgb + (1 - w.sum(1, keepdim=True)) * bg).reshape(y1 - y0, x1 - x0, 3)
        img = img.clamp(0, 1).cpu().numpy()
        return (img * 255 + 0.5).astype(np.uint8)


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
        return GaussianSplatRenderer(backend=backend, **kwargs)
    raise ValueError(f"Unsupported render_backend: {render_backend!r}. Expected 'mujoco' or '3dgs'.")
