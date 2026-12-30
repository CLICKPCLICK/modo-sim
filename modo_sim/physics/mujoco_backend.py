# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Deterministic MuJoCo physics backend and rigid-body pose extractor."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import mujoco
import numpy as np

DEFAULT_SCENE_PATH = Path(__file__).resolve().parent / "assets" / "push_t.xml"
PUSH_L_SCENE_PATH = Path(__file__).resolve().parent / "assets" / "push_l.xml"
PUSH_T_POSTS_SCENE_PATH = Path(__file__).resolve().parent / "assets" / "push_t_posts.xml"
PUSH_T_CONTACT_SCENE_PATH = Path(__file__).resolve().parent / "assets" / "push_t_contact.xml"
PUSH_T_PATCHES_SCENE_PATH = Path(__file__).resolve().parent / "assets" / "push_t_patches.xml"
# Table regions that scale the block's sliding friction (ModoPushTPatches-v0); see _patch_friction_scale.
FRICTION_PATCH_PREFIX = "friction_patch"
ARM_PUSH_T_SCENE_PATH = Path(__file__).resolve().parent / "assets" / "arm_push_t.xml"
PUSH_U_SCENE_PATH = Path(__file__).resolve().parent / "assets" / "push_u.xml"
INSERT_SCENE_PATH = Path(__file__).resolve().parent / "assets" / "insert.xml"
PUSH_TWO_SCENE_PATH = Path(__file__).resolve().parent / "assets" / "push_two.xml"
OBSTACLE_PREFIX = "obstacle"
SPAWN_OBSTACLE_GAP = 0.01  # metres of free space required between obstacles and spawned bodies
# reset_mode="wide" (out-of-distribution start states, issue #149)
WIDE_MIN_TARGET_DIST = 0.10   # m between the block and the target position
WIDE_MIN_YAW = np.pi / 2      # rad of block rotation away from the target
WIDE_MIN_PUSHER_DIST = 0.18   # m between the pusher and the block centre
TRACKED_BODIES = ("pusher", "t_block")
T_BLOCK_GEOMS = ("t_block_bar", "t_block_stem")

PoseDict = Dict[str, Dict[str, np.ndarray]]


# One unit of a delta action moves the pusher target 2 cm; the pusher stays within +-31.5 cm of the table centre.
ACTION_SCALE = 0.02
WORKSPACE_LIMIT = 0.315

class MujocoBackend:
    """Deterministic MuJoCo simulation wrapper for tabletop Push-T manipulation.

    Exposes a clean physics + pose contract (`get_object_poses`) so downstream
    neural world models and 3D Gaussian Splatting (3DGS) renderers can bind
    directly to rigid-body world poses without touching MuJoCo internals.
    """

    # Start distribution of ``reset`` ("default" or "wide"). Declared for type checkers only: a plain backend has
    # no such attribute (``reset`` reads it with a "default" fallback); the environment sets it on its backend.
    reset_mode: str

    def __init__(
        self,
        xml_path: str | Path | None = None,
        action_scale: float = ACTION_SCALE,
        workspace_limit: float = WORKSPACE_LIMIT,
        default_width: int = 128,
        default_height: int = 128,
    ) -> None:
        self.xml_path = Path(xml_path) if xml_path is not None else DEFAULT_SCENE_PATH
        if not self.xml_path.exists():
            raise FileNotFoundError(f"MJCF scene not found: {self.xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.action_scale = float(action_scale)
        self.workspace_limit = float(workspace_limit)
        self._default_width = int(default_width)
        self._default_height = int(default_height)

        # Cache body/joint IDs and qpos/dof addresses for zero-overhead state reads.
        self._body_ids = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in (*TRACKED_BODIES, "target_t")
        }
        for name, bid in self._body_ids.items():
            if bid < 0:
                raise ValueError(f"Required body '{name}' missing in MJCF scene.")

        self._qpos_idx = {
            jname: self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            ]
            for jname in ("t_x", "t_y", "t_yaw", "pusher_x", "pusher_y")
        }
        self._qpx, self._qpy = int(self._qpos_idx["pusher_x"]), int(self._qpos_idx["pusher_y"])
        self._dof_idx = {
            jname: self.model.jnt_dofadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            ]
            for jname in ("t_x", "t_y", "t_yaw", "pusher_x", "pusher_y")
        }
        self._target_mocap_id = int(self.model.body_mocapid[self._body_ids["target_t"]])

        # T-block footprint as axis-aligned boxes (center_xy, half_extent_xy) in the block frame.
        self.t_boxes: list[tuple[np.ndarray, np.ndarray]] = []
        # The bar and stem come first (Push-T and Push-L have only these two); shapes with more parts add
        # further boxes named ``t_block_*`` on the same body, in name order. The boxes must not overlap.
        block_body = self._body_ids["t_block"]
        extra = sorted(
            name for gid in range(self.model.ngeom)
            if int(self.model.geom_bodyid[gid]) == block_body
            and (name := mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("t_block_")
            and name not in T_BLOCK_GEOMS
        )
        for gname in (*T_BLOCK_GEOMS, *extra):
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid < 0:
                raise ValueError(f"Required geom '{gname}' missing in MJCF scene.")
            self.t_boxes.append(
                (self.model.geom_pos[gid][:2].copy(), self.model.geom_size[gid][:2].copy())
            )
        self.t_area = float(sum(4.0 * h[0] * h[1] for _, h in self.t_boxes))
        # Spawn clearance between pusher and block centre: 0.145 m for the T (unchanged, so
        # ModoPushT-v0 seeds give the same episodes), larger for shapes that reach further.
        reach = max(float(np.hypot(abs(c[0]) + h[0], abs(c[1]) + h[1])) for c, h in self.t_boxes)
        self.spawn_clearance = max(0.145, reach + 0.03)
        self._coverage_grid = self._build_coverage_grid(resolution=0.005)

        # Static obstacles (geoms named "obstacle*", e.g. the posts of ModoPushTPosts-v0) and the
        # moving geoms that must not start inside them. Scenes without obstacles are unaffected.
        self.obstacle_geom_ids = [
            g for g in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(OBSTACLE_PREFIX)
        ]
        self._moving_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in (*T_BLOCK_GEOMS, "pusher_geom")
        ]

        # Friction patches (ModoPushTPatches-v0): axis-aligned table regions, each with a factor (the custom numeric
        # of the same name), that scale the block's joint friction while the block is over them. Scenes without
        # geoms named "friction_patch*" are unaffected.
        self.friction_patches: list[tuple[np.ndarray, np.ndarray, float]] = []
        for g in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if gname.startswith(FRICTION_PATCH_PREFIX):
                nid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, gname)
                if nid < 0:
                    raise ValueError(f"friction patch '{gname}' needs a <numeric name=\"{gname}\"> factor")
                factor = float(self.model.numeric_data[self.model.numeric_adr[nid]])
                self.friction_patches.append((self.model.geom_pos[g][:2].copy(), self.model.geom_size[g][:2].copy(),
                                              factor))
        if self.friction_patches:
            self._patch_dofs = [self._dof_idx[j] for j in ("t_x", "t_y", "t_yaw")]
            self._patch_base = self.model.dof_frictionloss[self._patch_dofs].copy()
            # A grid of about 120 points over the footprint, in proportion to each box's area (113 for the T).
            pts = []
            for c, h in self.t_boxes:
                n = max(2, int(round(np.sqrt(120 * 4 * h[0] * h[1] / self.t_area))))
                gx, gy = np.meshgrid((np.arange(n) + 0.5) / n * 2 - 1, (np.arange(n) + 0.5) / n * 2 - 1)
                pts.append(c + np.stack([gx.ravel() * h[0], gy.ravel() * h[1]], 1))
            self._patch_points = np.concatenate(pts)

        self._renderer: mujoco.Renderer | None = None
        self._renderer_size: tuple[int, int] | None = None
        self._rng = np.random.default_rng(0)

        self.reset(seed=0)

    def patch_friction_scale(self, data: mujoco.MjData | None = None) -> float:
        """Mean friction-patch factor under the block (1.0 off the patches and in scenes without patches)."""
        if not self.friction_patches:
            return 1.0
        d = self.data if data is None else data
        x, y = d.qpos[self._qpos_idx["t_x"]], d.qpos[self._qpos_idx["t_y"]]
        yaw = d.qpos[self._qpos_idx["t_yaw"]]
        c, s = np.cos(yaw), np.sin(yaw)
        p = self._patch_points
        w = np.stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]], 1)
        f = np.ones(len(w))
        for centre, half, factor in self.friction_patches:
            inside = np.all(np.abs(w - centre) <= half, axis=1)
            f[inside] = factor
        return float(f.mean())

    def reset(self, seed: int | None = None) -> PoseDict:
        """Reset simulation state deterministically from ``seed``.

        ``self.reset_mode`` (default ``"default"``) picks the start distribution. ``"wide"`` (opt-in, for
        out-of-distribution start states, issue #149) keeps the same table area but draws the block at least
        10 cm from the target and turned more than 90 degrees, and the pusher at least 18 cm from the block.
        The default draws are unchanged.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if getattr(self, "reset_mode", "default") == "wide":
            return self._reset_wide()

        for _ in range(1000):
            mujoco.mj_resetData(self.model, self.data)

            # Sample T-block pose away from boundaries and not trivially solved.
            while True:
                t_x = float(self._rng.uniform(-0.16, 0.16))
                t_y = float(self._rng.uniform(-0.16, 0.16))
                t_yaw = float(self._rng.uniform(-np.pi, np.pi))
                if np.hypot(t_x, t_y) > 0.05 or abs(t_yaw) > 0.35:
                    break

            # Sample pusher position outside T-block clearance radius to avoid overlap.
            while True:
                p_x = float(self._rng.uniform(-0.25, 0.25))
                p_y = float(self._rng.uniform(-0.25, 0.25))
                if np.hypot(p_x - t_x, p_y - t_y) >= self.spawn_clearance:
                    break

            self.data.qpos[self._qpos_idx["t_x"]] = t_x
            self.data.qpos[self._qpos_idx["t_y"]] = t_y
            self.data.qpos[self._qpos_idx["t_yaw"]] = t_yaw
            self.data.qpos[self._qpos_idx["pusher_x"]] = p_x
            self.data.qpos[self._qpos_idx["pusher_y"]] = p_y

            # Match position actuator targets to initial pusher coordinates.
            self.data.ctrl[0] = p_x
            self.data.ctrl[1] = p_y

            mujoco.mj_forward(self.model, self.data)
            # Without obstacles the first draw is always kept, so existing tasks keep their seeds.
            if self._clear_of_obstacles():
                break
        return self.get_object_poses()

    def set_start_pose(self, t_x: float, t_y: float, t_yaw: float, pusher_x: float, pusher_y: float) -> PoseDict:
        """Put the block and the pusher at a given start (at rest), as :meth:`reset` does for a drawn one."""
        mujoco.mj_resetData(self.model, self.data)
        for k, v in (("t_x", t_x), ("t_y", t_y), ("t_yaw", t_yaw), ("pusher_x", pusher_x), ("pusher_y", pusher_y)):
            self.data.qpos[self._qpos_idx[k]] = float(v)
        self.data.ctrl[0], self.data.ctrl[1] = float(pusher_x), float(pusher_y)
        mujoco.mj_forward(self.model, self.data)
        return self.get_object_poses()

    def _reset_wide(self) -> PoseDict:
        """``reset_mode="wide"``: block far from the target and strongly turned, pusher far from the block."""
        for _ in range(1000):
            mujoco.mj_resetData(self.model, self.data)
            while True:
                t_x = float(self._rng.uniform(-0.16, 0.16))
                t_y = float(self._rng.uniform(-0.16, 0.16))
                t_yaw = float(self._rng.uniform(-np.pi, np.pi))
                if np.hypot(t_x, t_y) >= WIDE_MIN_TARGET_DIST and abs(t_yaw) >= WIDE_MIN_YAW:
                    break
            while True:
                p_x = float(self._rng.uniform(-0.25, 0.25))
                p_y = float(self._rng.uniform(-0.25, 0.25))
                if np.hypot(p_x - t_x, p_y - t_y) >= max(self.spawn_clearance, WIDE_MIN_PUSHER_DIST):
                    break
            self.data.qpos[self._qpos_idx["t_x"]] = t_x
            self.data.qpos[self._qpos_idx["t_y"]] = t_y
            self.data.qpos[self._qpos_idx["t_yaw"]] = t_yaw
            self.data.qpos[self._qpos_idx["pusher_x"]] = p_x
            self.data.qpos[self._qpos_idx["pusher_y"]] = p_y
            self.data.ctrl[0] = p_x
            self.data.ctrl[1] = p_y
            mujoco.mj_forward(self.model, self.data)
            if self._clear_of_obstacles():
                break
        return self.get_object_poses()

    def _clear_of_obstacles(self, gap: float = SPAWN_OBSTACLE_GAP) -> bool:
        """True if the block and pusher are at least ``gap`` metres from every obstacle."""
        fromto = np.zeros(6)
        for og in self.obstacle_geom_ids:
            for mg in self._moving_geom_ids:
                if mujoco.mj_geomDistance(self.model, self.data, mg, og, gap, fromto) < gap:
                    return False
        return True

    def apply_action(
        self, action: np.ndarray, data: mujoco.MjData | None = None, mode: str = "delta"
    ) -> None:
        """Set pusher position targets from a normalized planar action.

        ``mode="delta"``: target = current pusher position + ``action * action_scale``.
        ``mode="position"``: ``action`` is the absolute target, normalized so that
        ``[-1, 1]`` spans ``[-workspace_limit, workspace_limit]`` (Diffusion-Policy style).

        ``data`` defaults to the live simulation; planners pass a scratch ``MjData``
        copy so imagined rollouts use exactly the same action semantics.
        """
        d = self.data if data is None else data
        a = np.asarray(action, dtype=np.float64).reshape(2)
        # Scalar min/max on Python floats: the same IEEE results as np.clip, without its per-call overhead
        # (this runs once per control step of every planner rollout; issue #444).
        a0 = min(max(float(a[0]), -1.0), 1.0)
        a1 = min(max(float(a[1]), -1.0), 1.0)
        if mode == "position":
            d.ctrl[0] = a0 * self.workspace_limit
            d.ctrl[1] = a1 * self.workspace_limit
            return
        if mode != "delta":
            raise ValueError(f"Unknown action mode {mode!r}; expected 'delta' or 'position'.")
        lim = self.workspace_limit
        qpos = d.qpos
        d.ctrl[0] = min(max(float(qpos[self._qpx]) + a0 * self.action_scale, -lim), lim)
        d.ctrl[1] = min(max(float(qpos[self._qpy]) + a1 * self.action_scale, -lim), lim)

    def step(
        self,
        action: np.ndarray,
        n_substeps: int = 10,
        data: mujoco.MjData | None = None,
        mode: str = "delta",
    ) -> None:
        """Advance physics by ``n_substeps`` using a normalized planar action."""
        d = self.data if data is None else data
        self.apply_action(action, data=d, mode=mode)
        if self.friction_patches:   # the block's friction for this control step, from where it is now
            self.model.dof_frictionloss[self._patch_dofs] = self._patch_base * self.patch_friction_scale(d)
        mujoco.mj_step(self.model, d, nstep=int(n_substeps))

    def _build_coverage_grid(self, resolution: float) -> np.ndarray:
        """Sample cell centres covering the T footprint (block frame) for overlap metrics."""
        pts = []
        for center, half in self.t_boxes:
            xs = np.arange(center[0] - half[0] + resolution / 2, center[0] + half[0], resolution)
            ys = np.arange(center[1] - half[1] + resolution / 2, center[1] + half[1], resolution)
            gx, gy = np.meshgrid(xs, ys)
            pts.append(np.stack([gx.ravel(), gy.ravel()], axis=1))
        # The boxes only touch along edges, so their samples never overlap.
        return np.concatenate(pts, axis=0)

    def t_contains(self, points_block: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Boolean mask of block-frame points inside the T footprint (grown by ``margin``)."""
        inside = np.zeros(len(points_block), dtype=bool)
        for center, half in self.t_boxes:
            rel = np.abs(points_block - center)
            inside |= np.all(rel <= half + margin, axis=1)
        return inside

    def coverage_metrics(self) -> tuple[float, float]:
        """Return ``(coverage, iou)`` of the T-block footprint against the target T-zone.

        ``coverage`` is the fraction of the target area covered by the block (the
        usual Push-T score); ``iou`` is intersection over union.
        """
        t_xy, t_yaw, _ = self.get_t_block_state()
        return self.coverage_from_pose(t_xy, t_yaw)

    def coverage_from_pose(self, t_xy: np.ndarray, t_yaw: float) -> tuple[float, float]:
        """``(coverage, iou)`` for a hypothetical T-block pose (used by planners)."""
        g_xy, g_yaw = self.get_target_pose()
        grid = self._coverage_grid
        cg, sg = np.cos(g_yaw), np.sin(g_yaw)
        world = grid @ np.array([[cg, sg], [-sg, cg]]) + g_xy
        ct, st = np.cos(t_yaw), np.sin(t_yaw)
        local = (world - t_xy) @ np.array([[ct, -st], [st, ct]])
        frac = float(np.mean(self.t_contains(local)))
        inter = frac * self.t_area
        iou = inter / max(2.0 * self.t_area - inter, 1e-12)
        return frac, float(iou)

    def get_proprio_state(self) -> np.ndarray:
        """Return robot proprioceptive state ``[pusher_x, pusher_y, pusher_vx, pusher_vy]``."""
        return np.array(
            [
                self.data.qpos[self._qpos_idx["pusher_x"]],
                self.data.qpos[self._qpos_idx["pusher_y"]],
                self.data.qvel[self._dof_idx["pusher_x"]],
                self.data.qvel[self._dof_idx["pusher_y"]],
            ],
            dtype=np.float32,
        )

    def get_t_block_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        """Return ``(xy_pos (2,), yaw, vel_xy_wz (3,))`` for the movable T-block."""
        xy = np.array(
            [
                self.data.qpos[self._qpos_idx["t_x"]],
                self.data.qpos[self._qpos_idx["t_y"]],
            ],
            dtype=np.float32,
        )
        yaw = float(self.data.qpos[self._qpos_idx["t_yaw"]])
        vel = np.array(
            [
                self.data.qvel[self._dof_idx["t_x"]],
                self.data.qvel[self._dof_idx["t_y"]],
                self.data.qvel[self._dof_idx["t_yaw"]],
            ],
            dtype=np.float32,
        )
        return xy, yaw, vel

    def get_target_pose(self) -> tuple[np.ndarray, float]:
        """Return target T-zone ``(xy_pos (2,), yaw)``."""
        mocap_pos = self.data.mocap_pos[self._target_mocap_id][:2].astype(np.float32)
        quat = self.data.mocap_quat[self._target_mocap_id]
        # Extract yaw around +Z from [w, x, y, z] quaternion.
        yaw = float(np.arctan2(2.0 * (quat[0] * quat[3] + quat[1] * quat[2]), 1.0 - 2.0 * (quat[2] ** 2 + quat[3] ** 2)))
        return mocap_pos.copy(), yaw

    def get_object_poses(self) -> PoseDict:
        """Return world-frame SE(3) poses for tracked dynamic bodies.

        Returns:
            Mapping from body name (``"pusher"``, ``"t_block"``) to:
              - ``"position"``: ``np.ndarray`` of shape ``(3,)`` (XYZ in meters)
              - ``"quaternion"``: ``np.ndarray`` of shape ``(4,)`` (``[w, x, y, z]``)
        """
        poses: PoseDict = {}
        for name in TRACKED_BODIES:
            bid = self._body_ids[name]
            poses[name] = {
                "position": self.data.xpos[bid].copy(),
                "quaternion": self.data.xquat[bid].copy(),
            }
        return poses

    def _ensure_renderer(self, width: int, height: int) -> mujoco.Renderer:
        """Lazily initialize or resize the MuJoCo offscreen RGB renderer."""
        if self._renderer is not None and self._renderer_size == (width, height):
            return self._renderer

        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

        try:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        except Exception as exc:
            gl_backend = os.environ.get("MUJOCO_GL", "<unset>")
            raise RuntimeError(
                f"Failed to initialize MuJoCo offscreen renderer (MUJOCO_GL={gl_backend}). "
                "On Linux, install libegl1 and use MUJOCO_GL=egl, or install OSMesa and use "
                "MUJOCO_GL=osmesa. On macOS and Windows, run from a desktop session with an "
                "available OpenGL context. If image observations are not needed, use obs_mode='state'."
            ) from exc

        self._renderer_size = (width, height)
        return self._renderer

    def render_rgb(self, width: int = 128, height: int = 128, camera: str = "top_cam") -> np.ndarray:
        """Render an ``(height, width, 3)`` uint8 RGB image from ``camera``."""
        renderer = self._ensure_renderer(width=width, height=height)
        renderer.update_scene(self.data, camera=camera)
        frame = renderer.render()
        return np.array(frame, dtype=np.uint8, copy=True)

    def delta_to_position(self, pusher_xy: np.ndarray, delta_action: np.ndarray) -> np.ndarray:
        """Convert delta actions (at pusher positions ``pusher_xy``) to normalized position actions.

        Works on single actions ``(2,)`` or batches ``(N, 2)``; the result commands
        exactly the same actuator target as the delta action did.
        """
        xy = np.asarray(pusher_xy, dtype=np.float64)
        a = np.clip(np.asarray(delta_action, dtype=np.float64), -1.0, 1.0)
        lim = self.workspace_limit
        target = np.clip(xy + a * self.action_scale, -lim, lim)
        return (target / lim).astype(np.float32)

    @property
    def dt(self) -> float:
        """Single MuJoCo integrator timestep in seconds."""
        return float(self.model.opt.timestep)

    def close(self) -> None:
        """Release offscreen OpenGL resources if allocated."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_size = None
