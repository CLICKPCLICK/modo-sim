# Copyright 2026 Junhao Chen (@yisuanwang), SIGS, Tsinghua University
# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy executable planar-pushing WorldModelAPI and non-privileged system identification.

Implements a lightweight, deterministic 2-D rigid-body planar-pushing world model for Push-T
(``privileged = False``, ``context = 2``):

* On ``--track mixed`` (primary image-context track), ``reset(frames, actions)`` initializes pose
  and finite-difference velocity solely from the ``K = 2`` overhead RGB frames via
  ``modo_sim.bench.pose_reader.read_pose`` without ever accessing MuJoCo state or XML parameters.
* On ``--track mixed-state`` (separate ablation), ``state_context = True`` subclasses may be
  wrapped with ``modo_sim.bench.world_model_api.StateContext`` to decouple readout error from
  dynamics error; those results are reported separately and never pooled with ``--track mixed``.
* ``exec_nominal`` uses effective model parameters fitted ONCE on nominal ``ModoPushT-v0`` from 20
  calibration episodes on calibration-only custom seeds ``100000-100009`` (10 seeds x 2 scripted
  exploration policies x 150 steps = 3,000 transitions) and keeps those parameters strictly fixed
  across all four conditions.
* ``exec_sysid`` represents condition-specific known-condition adaptation using the exact same
  pure-NumPy physics structure, re-fitting only its low-dimensional scalar parameters from the 20
  condition-specific calibration episodes on calibration-only custom seeds ``100000-100009``.
* Calibration information-channel disclosure:
  1. Trajectory collection runs state-informed scripted exploration policies (``chase_eps0``,
     ``chase_eps0.3``) inside MuJoCo using ``obs["state"]`` solely to generate contact-rich
     interaction rollouts.
  2. The parameter fitter (``fit_physics_params``) receives ONLY RGB-derived 6-D poses from
     ``modo_sim.bench.pose_reader.read_pose(obs["rgb"])`` and nominal converted delta actions
     (``privileged = False``; zero MuJoCo state, XML, or condition-flag access).
  3. Ground-truth MuJoCo state is used solely for simulator execution and benchmark evaluation.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import mujoco
import numpy as np
import scipy
from scipy.optimize import minimize, minimize_scalar

import modo_sim
from modo_sim.bench.policies import make_policy, to_delta
from modo_sim.bench.pose_reader import PUSHER_R, T_BOXES, blue_mask, read_pose, read_pusher
from modo_sim.bench.splits import seed_overlaps
from modo_sim.bench.world_model_api import POSE_IDX, WorldModelAPI
from modo_sim.physics.mujoco_backend import ACTION_SCALE, WORKSPACE_LIMIT, MujocoBackend

# Calibration-only custom seeds: explicitly distinct from Modo's dev (200000-599999)
# and locked test (900000-999999) ranges.
CALIBRATION_CUSTOM_SEEDS: tuple[int, ...] = tuple(range(100_000, 100_010))
# Pure geometric reactive pushing policies (no MuJoCo XML copy, no learned weights).
CALIBRATION_POLICY_SPECS: tuple[tuple[Any, ...], ...] = (("chase", 0.0), ("chase", 0.3))
CALIBRATION_HORIZON: int = 150
CALIBRATION_EPISODES_PER_CONDITION: int = len(CALIBRATION_CUSTOM_SEEDS) * len(CALIBRATION_POLICY_SPECS)
CALIBRATION_TRANSITIONS_PER_CONDITION: int = CALIBRATION_EPISODES_PER_CONDITION * CALIBRATION_HORIZON

CTRL_DT: float = 0.02
N_SUBSTEPS: int = 10
SUBSTEP_DT: float = CTRL_DT / N_SUBSTEPS
ARENA_LIMIT: float = 0.34

# Analytical uniform-density 2-D T-block geometry derived solely from public T_BOXES.
_BOX_DATA: tuple[tuple[float, float, float, float], ...] = tuple(
    (float(c[0]), float(c[1]), float(h[0]), float(h[1])) for c, h in T_BOXES
)
_AREAS = tuple(4.0 * hx * hy for _, _, hx, hy in _BOX_DATA)
_TOTAL_AREA = sum(_AREAS)
Y_COM: float = sum(a * cy for a, (_, cy, _, _) in zip(_AREAS, _BOX_DATA)) / _TOTAL_AREA
R_GYR_SQ: float = (
    sum(
        a * (((2.0 * hx) ** 2 + (2.0 * hy) ** 2) / 12.0 + cx**2 + (cy - Y_COM) ** 2)
        for a, (cx, cy, hx, hy) in zip(_AREAS, _BOX_DATA)
    )
    / _TOTAL_AREA
)

# Precomputed local corners of both T-block boxes for arena-rail containment.
_LOCAL_CORNERS_X = np.array(
    [cx + sx * hx for cx, _, hx, _ in _BOX_DATA for sx in (-1.0, 1.0) for _ in (-1.0, 1.0)],
    dtype=np.float64,
)
_LOCAL_CORNERS_Y = np.array(
    [cy + sy * hy for _, cy, _, hy in _BOX_DATA for _ in (-1.0, 1.0) for sy in (-1.0, 1.0)],
    dtype=np.float64,
)

DEFAULT_CALIBRATED_PARAMS_PATH = (
    Path(__file__).resolve().parents[1] / "research" / "results" / "phase1_intervention" / "calibrated_params.json"
)
CALIBRATION_FINGERPRINT_SCHEMA = "phase1_calibration_fingerprint_v1"
CALIBRATION_SOURCE_FILES: tuple[str, ...] = (
    "benchmarks/phase1_action_gain.py",
    "benchmarks/phase1_exec_world_model.py",
)


def assert_calibration_seeds_disjoint(seeds: Sequence[int] = CALIBRATION_CUSTOM_SEEDS) -> dict[str, list]:
    """Assert zero overlap between calibration-only custom seeds and Modo's dev/test ranges."""
    overlaps = seed_overlaps(seeds)
    if overlaps["dev"] or overlaps["test"]:
        raise ValueError(
            f"Calibration-only custom seeds overlap benchmark splits: {overlaps!r}. "
            "Must stay strictly disjoint from dev (200000-599999) and locked test (900000-999999)."
        )
    return overlaps


@dataclass(frozen=True)
class PhysicsParams:
    """Immutable low-dimensional physical parameters of the pure-NumPy planar-pushing simulator.

    All mass-normalized dynamics use unit block mass ``m_b = 1.0``, so ``mass_ratio = m_p / m_b``
    and block friction/damping parameters are expressed directly as effective accelerations/rates.
    """

    action_gain: float = 1.0
    pusher_kp: float = 9960.0
    pusher_damping: float = 100.0
    block_lin_friction: float = 5.5
    block_lin_damping: float = 9.0
    block_ang_friction: float = 16.0
    block_ang_damping: float = 8.0
    contact_mu: float = 0.25
    mass_ratio: float = 0.18
    contact_compliance: float = 0.002

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhysicsParams:
        return cls(**{k: float(data[k]) for k in cls.__dataclass_fields__})

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


# Initial uncalibrated physical prior (used solely as optimization starting point).
PRIOR_PARAMS = PhysicsParams()


def compute_calibration_fingerprint(
    seeds: Sequence[int] = CALIBRATION_CUSTOM_SEEDS,
    policy_specs: Sequence[tuple[Any, ...]] = CALIBRATION_POLICY_SPECS,
    horizon: int = CALIBRATION_HORIZON,
    use_rgb_readout: bool = True,
    root: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Deterministic SHA-256 fingerprint over calibration code, config, policies, seeds, and versions.

    Used to guarantee cached ``calibrated_params.json`` artifacts are never silently reused across
    source changes, seed/policy budget changes, or MuJoCo/NumPy/SciPy version mismatches.
    """
    repo_root = root or Path(__file__).resolve().parents[1]
    src_hashes: dict[str, str] = {}
    for rel in CALIBRATION_SOURCE_FILES:
        p = repo_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Calibration source file missing for fingerprint: {p}")
        src_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    payload: dict[str, Any] = {
        "schema": CALIBRATION_FINGERPRINT_SCHEMA,
        "source_file_sha256": src_hashes,
        "seeds": [int(s) for s in seeds],
        "policy_specs": [[x for x in spec] for spec in policy_specs],
        "horizon": int(horizon),
        "use_rgb_readout": bool(use_rgb_readout),
        "prior_params": PRIOR_PARAMS.to_dict(),
        "versions": {
            "modo_sim": modo_sim.__version__,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), payload


def validate_calibration_artifact(
    cal_data: dict[str, Any],
    expected_fingerprint: str,
    required_conditions: Sequence[str] = (),
    source_label: str = "calibrated_params.json",
) -> None:
    """Validate fingerprint, required conditions, and per-condition ``params_sha256`` integrity."""
    stored_fp = cal_data.get("calibration_fingerprint")
    if not isinstance(stored_fp, str) or not stored_fp:
        raise ValueError(
            f"Calibration artifact {source_label} is missing 'calibration_fingerprint'; "
            "refusing to reuse unverified calibration parameters (re-run with --force-calibration)."
        )
    if stored_fp != expected_fingerprint:
        raise ValueError(
            f"Stale or mismatched calibration artifact {source_label}: "
            f"stored fingerprint {stored_fp[:12]} != expected {expected_fingerprint[:12]}. "
            "Refusing to silently reuse parameters; re-run calibration with --force-calibration "
            "or pass a matching --calibrated-params file."
        )
    conditions = cal_data.get("conditions")
    if not isinstance(conditions, dict):
        raise ValueError(f"Calibration artifact {source_label} has no 'conditions' mapping.")
    missing = [c for c in required_conditions if c not in conditions]
    if missing:
        raise ValueError(
            f"Calibration artifact {source_label} is missing required condition(s): {missing}. "
            f"Available: {sorted(conditions.keys())}."
        )
    expected_fields = set(PhysicsParams.__dataclass_fields__)
    for cond_name, entry in conditions.items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"Calibration artifact {source_label} condition {cond_name!r} must be a mapping."
            )
        raw_params = entry.get("params")
        if not isinstance(raw_params, dict):
            raise ValueError(
                f"Calibration artifact {source_label} condition {cond_name!r} is missing a 'params' mapping."
            )
        raw_keys = set(raw_params.keys())
        if raw_keys != expected_fields:
            missing_keys = sorted(expected_fields - raw_keys)
            extra_keys = sorted(raw_keys - expected_fields)
            raise ValueError(
                f"Calibration artifact {source_label} condition {cond_name!r} has invalid 'params' keys "
                f"(missing={missing_keys}, unexpected={extra_keys})."
            )
        for field_name, val in raw_params.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(
                    f"Calibration artifact {source_label} condition {cond_name!r} parameter "
                    f"{field_name!r} must be a finite number, got {val!r}."
                )
        diagnostics = entry.get("diagnostics")
        stored_sha = diagnostics.get("params_sha256") if isinstance(diagnostics, dict) else None
        if not isinstance(stored_sha, str) or not stored_sha:
            raise ValueError(
                f"Calibration artifact {source_label} condition {cond_name!r} is missing "
                "'diagnostics.params_sha256'; refusing to reuse unverified parameters."
            )
        recomputed_sha = PhysicsParams.from_dict(raw_params).sha256()
        if stored_sha != recomputed_sha:
            raise ValueError(
                f"Calibration artifact {source_label} condition {cond_name!r} has mismatched params_sha256: "
                f"stored {stored_sha[:12]} != recomputed {recomputed_sha[:12]}. "
                "Refusing to reuse modified or corrupted calibration parameters."
            )


def _wrap_pi_arr(angle: np.ndarray) -> np.ndarray:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _wrap_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _step_rigid_body_batch(
    states: np.ndarray,
    actions: np.ndarray,
    params: PhysicsParams,
) -> np.ndarray:
    """Vectorized 2-D rigid-body planar-pushing step over a batch ``(B, 10)`` of internal states.

    Internal state layout:
      ``[px, py, pvx, pvy, cx, cy, yaw, cvx, cvy, omega]``
    where ``(cx, cy)`` is the T-block centre of mass in world metres.
    Both ``step()`` (with ``B = 1``) and ``step_batch()`` call this exact function, guaranteeing
    exact single-vs-batch numerical parity.
    """
    st = np.asarray(states, dtype=np.float64)
    act = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)

    px = st[:, 0].copy()
    py = st[:, 1].copy()
    pvx = st[:, 2].copy()
    pvy = st[:, 3].copy()
    cx = st[:, 4].copy()
    cy = st[:, 5].copy()
    yaw = st[:, 6].copy()
    cvx = st[:, 7].copy()
    cvy = st[:, 8].copy()
    omega = st[:, 9].copy()

    # Position controller target is fixed once per control step from current pusher xy,
    # matching MujocoBackend.apply_action(..., mode="delta").
    step_scale = ACTION_SCALE * params.action_gain
    target_x = np.clip(px + act[:, 0] * step_scale, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
    target_y = np.clip(py + act[:, 1] * step_scale, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)

    dt = SUBSTEP_DT
    kp = params.pusher_kp
    cp = params.pusher_damping
    # Semi-implicit Euler (explicit spring, implicit viscous damping) matches MuJoCo implicitfast.
    p_denom = 1.0 + dt * cp

    inv_mp = 1.0 / max(params.mass_ratio, 1e-4)
    inv_mb = 1.0
    inv_ib = 1.0 / R_GYR_SQ
    mu_c = max(0.0, params.contact_mu)
    cfm = max(1e-6, params.contact_compliance)
    beta_baumgarte = 0.25
    r_sq = PUSHER_R * PUSHER_R

    lin_damp_denom = 1.0 + dt * max(0.0, params.block_lin_damping)
    ang_damp_denom = 1.0 + dt * max(0.0, params.block_ang_damping)
    lin_fric_dv = dt * max(0.0, params.block_lin_friction)
    ang_fric_dw = dt * max(0.0, params.block_ang_friction)

    for _ in range(N_SUBSTEPS):
        # 1. Implicitly damped PD pusher velocity update toward control-step target.
        pvx = (pvx + dt * kp * (target_x - px)) / p_denom
        pvy = (pvy + dt * kp * (target_y - py)) / p_denom

        cs = np.cos(yaw)
        sn = np.sin(yaw)
        tx = cx + sn * Y_COM
        ty = cy - cs * Y_COM

        dx_w = px - tx
        dy_w = py - ty
        p_lx = cs * dx_w + sn * dy_w
        p_ly = -sn * dx_w + cs * dy_w

        # 2. Pusher-vs-T-block contact detection & 2-iteration sequential impulse resolution.
        box_contacts = []
        for bcx, bcy, hx, hy in _BOX_DATA:
            qlx = np.clip(p_lx, bcx - hx, bcx + hx)
            qly = np.clip(p_ly, bcy - hy, bcy + hy)
            dlx = p_lx - qlx
            dly = p_ly - qly
            dist_sq = dlx * dlx + dly * dly
            active = dist_sq < r_sq
            if not np.any(active):
                continue
            dist = np.sqrt(np.maximum(dist_sq, 1e-24))
            outside = dist_sq > 1e-14
            rx_in = hx - np.abs(p_lx - bcx)
            ry_in = hy - np.abs(p_ly - bcy)
            push_x = rx_in <= ry_in
            nlx_in = np.where(push_x, np.where(p_lx >= bcx, 1.0, -1.0), 0.0)
            nly_in = np.where(push_x, 0.0, np.where(p_ly >= bcy, 1.0, -1.0))
            pen_in = PUSHER_R + np.where(push_x, rx_in, ry_in)

            nlx = np.where(outside, dlx / dist, nlx_in)
            nly = np.where(outside, dly / dist, nly_in)
            pen = np.where(outside, PUSHER_R - dist, pen_in)

            # Normal pointing from pusher -> block in world frame.
            nx = -(cs * nlx - sn * nly)
            ny = -(sn * nlx + cs * nly)
            cwx = tx + cs * qlx - sn * qly
            cwy = ty + sn * qlx + cs * qly
            box_contacts.append((active, cwx, cwy, nx, ny, pen))

        if box_contacts:
            for _it in range(2):
                for active, cwx, cwy, nx, ny, pen in box_contacts:
                    rx = cwx - cx
                    ry = cwy - cy
                    vbx = cvx - omega * ry
                    vby = cvy + omega * rx
                    rvx = vbx - pvx
                    rvy = vby - pvy

                    rn = rx * ny - ry * nx
                    k_n = inv_mp + inv_mb + rn * rn * inv_ib + cfm
                    vn = rvx * nx + rvy * ny
                    jn = np.where(active, np.maximum(0.0, (beta_baumgarte * pen / dt - vn) / k_n), 0.0)

                    jx = jn * nx
                    jy = jn * ny
                    cvx += jx * inv_mb
                    cvy += jy * inv_mb
                    omega += (rx * jy - ry * jx) * inv_ib
                    pvx -= jx * inv_mp
                    pvy -= jy * inv_mp

                    # Tangential Coulomb friction impulse.
                    tx_v, ty_v = -ny, nx
                    vbx = cvx - omega * ry
                    vby = cvy + omega * rx
                    vt = (vbx - pvx) * tx_v + (vby - pvy) * ty_v
                    rt = rx * ty_v - ry * tx_v
                    k_t = inv_mp + inv_mb + rt * rt * inv_ib + cfm
                    lim = mu_c * jn
                    jt = np.where(active, np.clip(-vt / k_t, -lim, lim), 0.0)

                    jtx = jt * tx_v
                    jty = jt * ty_v
                    cvx += jtx * inv_mb
                    cvy += jty * inv_mb
                    omega += (rx * jty - ry * jtx) * inv_ib
                    pvx -= jtx * inv_mp
                    pvy -= jty * inv_mp

        # 3. Arena containment rails (x, y in [-ARENA_LIMIT, ARENA_LIMIT]).
        # Fast bounding check: only resolve rail corners for slots near the perimeter.
        near_wall = (np.abs(cx) > 0.20) | (np.abs(cy) > 0.20)
        if np.any(near_wall):
            wx = tx[:, None] + cs[:, None] * _LOCAL_CORNERS_X[None, :] - sn[:, None] * _LOCAL_CORNERS_Y[None, :]
            wy = ty[:, None] + sn[:, None] * _LOCAL_CORNERS_X[None, :] + cs[:, None] * _LOCAL_CORNERS_Y[None, :]
            for k in range(len(_LOCAL_CORNERS_X)):
                wkx = wx[:, k]
                wky = wy[:, k]
                for axis_pen, wnx, wny in (
                    (wkx - ARENA_LIMIT, -1.0, 0.0),
                    (-ARENA_LIMIT - wkx, 1.0, 0.0),
                    (wky - ARENA_LIMIT, 0.0, -1.0),
                    (-ARENA_LIMIT - wky, 0.0, 1.0),
                ):
                    hit = near_wall & (axis_pen > 0.0)
                    if not np.any(hit):
                        continue
                    rx = wkx - cx
                    ry = wky - cy
                    vbx = cvx - omega * ry
                    vby = cvy + omega * rx
                    vn = vbx * wnx + vby * wny
                    rn = rx * wny - ry * wnx
                    k_n = inv_mb + rn * rn * inv_ib + cfm
                    jn = np.where(hit, np.maximum(0.0, (beta_baumgarte * axis_pen / dt - vn) / k_n), 0.0)
                    cvx += jn * wnx * inv_mb
                    cvy += jn * wny * inv_mb
                    omega += (rx * jn * wny - ry * jn * wnx) * inv_ib

        # 4. Tabletop viscous damping + dry Coulomb friction on T-block.
        cvx /= lin_damp_denom
        cvy /= lin_damp_denom
        speed = np.hypot(cvx, cvy)
        scale = np.where(speed > 1e-12, np.maximum(0.0, speed - lin_fric_dv) / np.maximum(speed, 1e-12), 0.0)
        cvx *= scale
        cvy *= scale

        omega /= ang_damp_denom
        omega = np.sign(omega) * np.maximum(0.0, np.abs(omega) - ang_fric_dw)

        # 5. Symplectic Euler position integration with workspace & arena clamps.
        px_next = px + dt * pvx
        hi_x = px_next > WORKSPACE_LIMIT
        lo_x = px_next < -WORKSPACE_LIMIT
        px = np.clip(px_next, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
        pvx = np.where(hi_x | lo_x, 0.0, pvx)

        py_next = py + dt * pvy
        hi_y = py_next > WORKSPACE_LIMIT
        lo_y = py_next < -WORKSPACE_LIMIT
        py = np.clip(py_next, -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
        pvy = np.where(hi_y | lo_y, 0.0, pvy)

        cx = np.clip(cx + dt * cvx, -ARENA_LIMIT, ARENA_LIMIT)
        cy = np.clip(cy + dt * cvy, -ARENA_LIMIT, ARENA_LIMIT)
        yaw = _wrap_pi_arr(yaw + dt * omega)

    return np.stack([px, py, pvx, pvy, cx, cy, yaw, cvx, cvy, omega], axis=1)


def _states_to_poses_batch(states: np.ndarray) -> np.ndarray:
    """Convert ``(B, 10)`` internal rigid-body states to ``(B, 6)`` benchmark poses."""
    cs = np.cos(states[:, 6])
    sn = np.sin(states[:, 6])
    tx = states[:, 4] + sn * Y_COM
    ty = states[:, 5] - cs * Y_COM
    return np.stack([states[:, 0], states[:, 1], tx, ty, cs, sn], axis=1).astype(np.float32)


def _init_state_from_poses(poses: np.ndarray) -> np.ndarray:
    """Build 10-D internal rigid-body state from ``K`` context poses via finite difference."""
    p_last = np.asarray(poses[-1], dtype=np.float64)
    px, py, tx, ty = float(p_last[0]), float(p_last[1]), float(p_last[2]), float(p_last[3])
    yaw = math.atan2(float(p_last[5]), float(p_last[4]))
    cs, sn = math.cos(yaw), math.sin(yaw)
    cx = tx - sn * Y_COM
    cy = ty + cs * Y_COM

    if len(poses) >= 2:
        p_prev = np.asarray(poses[-2], dtype=np.float64)
        yaw_prev = math.atan2(float(p_prev[5]), float(p_prev[4]))
        cs0, sn0 = math.cos(yaw_prev), math.sin(yaw_prev)
        cx0 = float(p_prev[2]) - sn0 * Y_COM
        cy0 = float(p_prev[3]) + cs0 * Y_COM
        pvx = (px - float(p_prev[0])) / CTRL_DT
        pvy = (py - float(p_prev[1])) / CTRL_DT
        cvx = (cx - cx0) / CTRL_DT
        cvy = (cy - cy0) / CTRL_DT
        omega = _wrap_pi(yaw - yaw_prev) / CTRL_DT
    else:
        pvx = pvy = cvx = cvy = omega = 0.0

    return np.array([px, py, pvx, pvy, cx, cy, yaw, cvx, cvy, omega], dtype=np.float64)


def _init_state_from_true_states(states: np.ndarray) -> np.ndarray:
    """Build 10-D internal state from ``StateContext`` true 11-D states (state-track ablation only)."""
    s = np.asarray(states[-1], dtype=np.float64)
    px, py, pvx, pvy = float(s[0]), float(s[1]), float(s[2]), float(s[3])
    tx, ty = float(s[4]), float(s[5])
    yaw = math.atan2(float(s[7]), float(s[6]))
    tvx, tvy, omega = float(s[8]), float(s[9]), float(s[10])
    cs, sn = math.cos(yaw), math.sin(yaw)
    cx = tx - sn * Y_COM
    cy = ty + cs * Y_COM
    cvx = tvx - cs * Y_COM * omega
    cvy = tvy - sn * Y_COM * omega
    return np.array([px, py, pvx, pvy, cx, cy, yaw, cvx, cvy, omega], dtype=np.float64)


_READ_POSE_CACHE: dict[tuple[bytes, tuple[float, ...] | None], np.ndarray] = {}


def _cached_read_pose(frame: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    """Lossless memoization of ``read_pose(frame, prev)`` keyed by exact RGB bytes and ``prev``."""
    arr = np.asarray(frame, dtype=np.uint8)
    digest = hashlib.blake2b(arr.tobytes(), digest_size=16).digest()
    prev_key = None if prev is None else tuple(float(x) for x in prev)
    key = (digest, prev_key)
    hit = _READ_POSE_CACHE.get(key)
    if hit is not None:
        return hit.copy()
    pose = read_pose(arr, prev)
    if len(_READ_POSE_CACHE) > 4096:
        _READ_POSE_CACHE.clear()
    _READ_POSE_CACHE[key] = pose.copy()
    return pose


class ExecutablePushTWorldModel(WorldModelAPI):
    """Pure-NumPy executable planar-pushing ``WorldModelAPI`` (``privileged = False``).

    On ``--track mixed``, ``reset`` reads poses exclusively from the ``K = 2`` overhead RGB frames
    using ``modo_sim.bench.pose_reader.read_pose`` and never touches ``states``.
    When ``state_context = True`` (used only under ``StateContext`` for the separate
    ``--track mixed-state`` ablation), ``reset`` reads the provided context states.
    """

    context = 2
    privileged = False
    predicts_velocity = False
    batched = True

    def __init__(
        self,
        params: PhysicsParams | None = None,
        name: str = "exec_pusht",
        state_context: bool = False,
    ) -> None:
        self.params: PhysicsParams = params or PRIOR_PARAMS
        self.name = str(name)
        self.state_context = bool(state_context)
        self._state: np.ndarray | None = None
        self._batch_states: np.ndarray | None = None

    def _reset_one(
        self, frames: np.ndarray, actions: np.ndarray, states: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        del actions
        k = self.context
        if self.state_context:
            if states is None:
                raise ValueError(f"{self.name}: state_context=True requires context states")
            poses = np.asarray(states[:k], dtype=np.float32)[:, POSE_IDX].copy()
            internal = _init_state_from_true_states(states[:k])
            return poses, internal
        prev: np.ndarray | None = None
        read_list: list[np.ndarray] = []
        for idx in range(k):
            p = _cached_read_pose(frames[idx], prev)
            read_list.append(p)
            prev = p
        poses = np.stack(read_list).astype(np.float32)
        internal = _init_state_from_poses(poses)
        return poses, internal

    def reset(
        self,
        frames: np.ndarray,
        actions: np.ndarray,
        states: np.ndarray | None = None,
    ) -> np.ndarray:
        poses, internal = self._reset_one(frames, actions, states)
        self._state = internal[None, :]
        return poses

    def step(self, action: np.ndarray) -> np.ndarray:
        if self._state is None:
            raise RuntimeError("step() called before reset()")
        act = np.asarray(action, dtype=np.float64).reshape(1, 2)
        self._state = _step_rigid_body_batch(self._state, act, self.params)
        return _states_to_poses_batch(self._state)[0]

    def reset_batch(
        self,
        frames: np.ndarray,
        actions: np.ndarray,
        states: np.ndarray | None = None,
    ) -> np.ndarray:
        poses_batch: list[np.ndarray] = []
        internals: list[np.ndarray] = []
        for b in range(len(frames)):
            st_b = None if states is None else states[b]
            poses, internal = self._reset_one(frames[b], actions[b], st_b)
            poses_batch.append(poses)
            internals.append(internal)
        self._batch_states = np.stack(internals, axis=0)
        return np.stack(poses_batch, axis=0)

    def step_batch(self, actions: np.ndarray) -> np.ndarray:
        if self._batch_states is None:
            raise RuntimeError("step_batch() called before reset_batch()")
        acts = np.asarray(actions, dtype=np.float64)
        self._batch_states = _step_rigid_body_batch(self._batch_states, acts, self.params)
        return _states_to_poses_batch(self._batch_states)


# ---------------------------------------------------------------------------
# Strictly non-privileged calibration from (obs_rgb -> read_pose, delta) only
# ---------------------------------------------------------------------------

@dataclass
class CalibrationTrajectory:
    """One non-privileged calibration trajectory collected on a calibration-only custom seed."""

    seed: int
    policy_name: str
    poses: np.ndarray   # (T + 1, 6) read strictly from RGB frames via read_pose
    deltas: np.ndarray  # (T, 2) converted nominal delta actions


def _collect_one_calibration_episode(args: tuple[str, int, tuple[Any, ...], int, bool]) -> CalibrationTrajectory:
    """Worker-safe collector for one calibration episode on a calibration-only custom seed."""
    env_id, seed, spec, horizon, use_rgb_readout = args
    # Ensure condition environments are registered in spawned worker processes.
    import modo_sim  # noqa: F401
    from benchmarks.phase1_action_gain import ACTION_GAIN_ENV_ID, DEFAULT_ACTION_GAIN, register_action_gain
    from modo_sim.bench.shift import SHIFTS, register_shift, shift_env_id

    if env_id == ACTION_GAIN_ENV_ID:
        register_action_gain(DEFAULT_ACTION_GAIN, ACTION_GAIN_ENV_ID)
    else:
        for sname in SHIFTS:
            if env_id == shift_env_id(sname):
                register_shift(sname)
                break

    nominal_backend = MujocoBackend()
    pol = make_policy(spec)
    obs_mode = "rgb_state" if use_rgb_readout else "state"
    env = gym.make(env_id, obs_mode=obs_mode, action_mode="delta").unwrapped
    try:
        obs, _ = env.reset(seed=int(seed))
        pol.reset(int(seed))
        pol_states = [obs["state"]]
        prev_blue: np.ndarray | None = None
        if use_rgb_readout:
            prev = read_pose(obs["rgb"], None)
            prev_blue = blue_mask(obs["rgb"])
            poses = [prev]
        else:
            poses = [np.asarray(obs["state"][POSE_IDX], dtype=np.float32)]
        deltas = []
        for _ in range(horizon):
            pos_a = pol(pol_states)
            d = to_delta(pos_a, pol_states[-1][:2], nominal_backend)
            obs, *_ = env.step(d)
            pol_states.append(obs["state"])
            deltas.append(d)
            if use_rgb_readout:
                cur_rgb = obs["rgb"]
                cur_blue = blue_mask(cur_rgb)
                if prev_blue is not None and np.array_equal(cur_blue, prev_blue):
                    # T-block pixels are bit-identical (pusher has not moved the block); only re-read pusher.
                    px, py = read_pusher(cur_rgb)
                    prev = np.array([px, py, prev[2], prev[3], prev[4], prev[5]], dtype=np.float32)
                else:
                    prev = read_pose(cur_rgb, prev)
                    prev_blue = cur_blue
                poses.append(prev)
            else:
                poses.append(np.asarray(obs["state"][POSE_IDX], dtype=np.float32))
        return CalibrationTrajectory(
            seed=int(seed),
            policy_name=pol.name,
            poses=np.asarray(poses, dtype=np.float32),
            deltas=np.asarray(deltas, dtype=np.float32),
        )
    finally:
        env.close()


def collect_calibration_trajectories(
    env_id: str,
    seeds: Sequence[int] = CALIBRATION_CUSTOM_SEEDS,
    policy_specs: Sequence[tuple[Any, ...]] = CALIBRATION_POLICY_SPECS,
    horizon: int = CALIBRATION_HORIZON,
    use_rgb_readout: bool = True,
    workers: int | None = None,
) -> list[CalibrationTrajectory]:
    """Collect calibration trajectories on calibration-only custom seeds ``100000-100009``.

    Data-collection disclosure:
      - Trajectory collection executes state-informed scripted exploration policies (``chase_eps0``,
        ``chase_eps0.3``) using ``obs["state"]`` to emit normalized position actions, which are
        converted to delta actions via nominal ``ACTION_SCALE = 0.02`` (matching the benchmark).
      - When ``use_rgb_readout=True`` (default and mandatory for Phase 1), the returned trajectories
        contain ONLY RGB-derived 6-D poses read via ``modo_sim.bench.pose_reader.read_pose`` and
        the nominal converted delta actions. Ground-truth MuJoCo states are never returned to the
        parameter fitter.
    """
    assert_calibration_seeds_disjoint(seeds)
    jobs = [(env_id, int(seed), tuple(spec), int(horizon), bool(use_rgb_readout)) for spec in policy_specs for seed in seeds]
    n_workers = workers if workers is not None else min(len(jobs), max(1, (os.cpu_count() or 1) // 2), 8)
    if n_workers <= 1 or len(jobs) <= 1:
        return [_collect_one_calibration_episode(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_collect_one_calibration_episode, jobs))


def _pack_windows(
    trajs: Sequence[CalibrationTrajectory],
    indices: Sequence[tuple[int, int]],
    steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack window initial internal states ``(W, 10)``, actions ``(W, S, 2)``, and targets ``(W, S, 6)``."""
    init_states = []
    acts = []
    targets = []
    for ti, t0 in indices:
        tr = trajs[ti]
        if t0 == 0:
            # Episode starts at rest (zero velocity).
            init_states.append(_init_state_from_poses(tr.poses[0:1]))
        else:
            init_states.append(_init_state_from_poses(tr.poses[t0 - 1 : t0 + 1]))
        acts.append(tr.deltas[t0 : t0 + steps])
        targets.append(tr.poses[t0 + 1 : t0 + steps + 1])
    return (
        np.stack(init_states, axis=0),
        np.stack(acts, axis=0).astype(np.float64),
        np.stack(targets, axis=0).astype(np.float64),
    )


def _rollout_packed_batch(
    init_states: np.ndarray,
    acts: np.ndarray,
    params: PhysicsParams,
) -> np.ndarray:
    """Vectorized open-loop rollout of all packed windows: returns ``(W, S, 6)`` poses."""
    W, S, _ = acts.shape
    st = init_states.copy()
    out = np.empty((W, S, 6), dtype=np.float64)
    for k in range(S):
        st = _step_rigid_body_batch(st, acts[:, k, :], params)
        out[:, k, :] = _states_to_poses_batch(st)
    return out


def _select_free_space_windows(
    trajs: Sequence[CalibrationTrajectory],
    window: int = 5,
    min_clearance: float = 0.145,
) -> list[tuple[int, int]]:
    """Windows where pusher stays clear of T-block and commands non-trivial motion (including t0=0 at rest)."""
    selected: list[tuple[int, int]] = []
    for ti, tr in enumerate(trajs):
        T = len(tr.deltas)
        p_xy = tr.poses[:, 0:2]
        t_xy = tr.poses[:, 2:4]
        dists = np.linalg.norm(p_xy - t_xy, axis=1)
        # Include t0 = 0 (acceleration from rest cleanly disambiguates action_gain vs pusher damping).
        if T > window and np.all(dists[0 : window + 1] > min_clearance):
            if float(np.linalg.norm(tr.deltas[0:window])) > 0.25:
                selected.append((ti, 0))
        for t0 in range(1, T - window, 2):
            if np.all(dists[t0 - 1 : t0 + window + 1] > min_clearance):
                if float(np.linalg.norm(tr.deltas[t0 : t0 + window])) > 0.25:
                    selected.append((ti, t0))
    return selected[:160]


def _select_contact_windows(
    trajs: Sequence[CalibrationTrajectory],
    window: int = 12,
    min_block_move: float = 0.005,
) -> list[tuple[int, int]]:
    """Contact-rich windows where the T-block actually translates or rotates."""
    selected: list[tuple[int, int]] = []
    for ti, tr in enumerate(trajs):
        T = len(tr.deltas)
        t_xy = tr.poses[:, 2:4]
        yaws = np.arctan2(tr.poses[:, 5], tr.poses[:, 4])
        for t0 in range(1, T - window, 4):
            dxy = float(np.linalg.norm(t_xy[t0 + window] - t_xy[t0]))
            dyaw = abs(_wrap_pi(float(yaws[t0 + window] - yaws[t0])))
            if dxy >= min_block_move or dyaw >= 0.05:
                selected.append((ti, t0))
    if len(selected) > 120:
        idx = np.linspace(0, len(selected) - 1, 120, dtype=int)
        selected = [selected[i] for i in idx]
    return selected


def _evaluate_params_on_trajectories(
    trajectories: Sequence[CalibrationTrajectory],
    params: PhysicsParams,
) -> dict[str, Any]:
    """Evaluate ``params`` on free-space (5-step) and contact-rich (12-step) rollout windows."""
    free_w = _select_free_space_windows(trajectories, window=5)
    contact_w = _select_contact_windows(trajectories, window=12)

    free_rmse_cm: float | None = None
    if free_w:
        f_init, f_acts, f_obs = _pack_windows(trajectories, free_w, steps=5)
        pred_p = _rollout_packed_batch(f_init, f_acts, params)[:, :, 0:2]
        diff = pred_p - f_obs[:, :, 0:2]
        free_rmse_cm = round(math.sqrt(max(0.0, float(np.mean(np.sum(diff * diff, axis=2))))) * 100.0, 4)

    xy_rmse_cm: float | None = None
    yaw_rmse_deg: float | None = None
    if contact_w:
        c_init, c_acts, c_obs = _pack_windows(trajectories, contact_w, steps=12)
        pred_c = _rollout_packed_batch(c_init, c_acts, params)
        xy_err = np.linalg.norm(pred_c[:, :, 2:4] - c_obs[:, :, 2:4], axis=2)
        pyaw = np.arctan2(pred_c[:, :, 5], pred_c[:, :, 4])
        oyaw = np.arctan2(c_obs[:, :, 5], c_obs[:, :, 4])
        yaw_err = np.abs(np.arctan2(np.sin(pyaw - oyaw), np.cos(pyaw - oyaw)))
        xy_rmse_cm = round(float(np.sqrt(np.mean(xy_err * xy_err))) * 100.0, 4)
        yaw_rmse_deg = round(float(math.degrees(np.sqrt(np.mean(yaw_err * yaw_err)))), 4)

    return {
        "n_trajectories": len(trajectories),
        "n_free_space_windows": len(free_w),
        "n_contact_windows": len(contact_w),
        "free_space_5step_pusher_rmse_cm": free_rmse_cm,
        "contact_12step_block_xy_rmse_cm": xy_rmse_cm,
        "contact_12step_block_yaw_rmse_deg": yaw_rmse_deg,
    }


def evaluate_heldout_calibration_validation(
    trajectories: Sequence[CalibrationTrajectory],
    fold_a_seeds: Sequence[int] | None = None,
    fold_b_seeds: Sequence[int] | None = None,
    init_params: PhysicsParams | None = None,
) -> dict[str, Any]:
    """2-fold held-out calibration validation and parameter-stability analysis within calibration seeds.

    Splits the calibration-only custom trajectories into two disjoint seed halves (by default
    ``100000-100004`` vs. ``100005-100009``), fits parameters independently on each half, evaluates
    12-step contact-window and 5-step free-space RMSE on the opposite held-out half, and reports
    cross-fold parameter stability. Never touches dev (``200000-599999``) or locked test
    (``900000-999999``) seeds.
    """
    all_seeds = sorted({t.seed for t in trajectories})
    assert_calibration_seeds_disjoint(all_seeds)
    if fold_a_seeds is None or fold_b_seeds is None:
        mid = len(all_seeds) // 2
        fold_a_set = set(all_seeds[:mid])
        fold_b_set = set(all_seeds[mid:])
    else:
        fold_a_set = {int(s) for s in fold_a_seeds}
        fold_b_set = {int(s) for s in fold_b_seeds}
    if not fold_a_set or not fold_b_set or (fold_a_set & fold_b_set):
        raise ValueError(
            f"Held-out calibration folds must be non-empty and disjoint: A={sorted(fold_a_set)}, B={sorted(fold_b_set)}"
        )

    trajs_a = [t for t in trajectories if t.seed in fold_a_set]
    trajs_b = [t for t in trajectories if t.seed in fold_b_set]
    params_a, diag_a = fit_physics_params(trajs_a, init_params=init_params)
    params_b, diag_b = fit_physics_params(trajs_b, init_params=init_params)

    val_a_on_b = _evaluate_params_on_trajectories(trajs_b, params_a)
    val_b_on_a = _evaluate_params_on_trajectories(trajs_a, params_b)

    fitted_keys = (
        "action_gain",
        "block_lin_friction",
        "block_lin_damping",
        "block_ang_friction",
        "block_ang_damping",
        "contact_mu",
        "mass_ratio",
    )
    pa_dict = params_a.to_dict()
    pb_dict = params_b.to_dict()
    stability: dict[str, dict[str, float]] = {}
    for k in fitted_keys:
        va, vb = float(pa_dict[k]), float(pb_dict[k])
        mean_v = 0.5 * (va + vb)
        rel_diff = abs(va - vb) / max(abs(mean_v), 1e-12)
        stability[k] = {
            "fold_a": round(va, 4),
            "fold_b": round(vb, 4),
            "mean": round(mean_v, 4),
            "relative_diff": round(rel_diff, 4),
        }

    def _avg(x: float | None, y: float | None) -> float | None:
        vals = [v for v in (x, y) if v is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "protocol": "2-fold disjoint-seed validation strictly within calibration-only custom seeds",
        "fold_a_seeds": sorted(fold_a_set),
        "fold_b_seeds": sorted(fold_b_set),
        "fold_a_fit_on_a": {
            "params": params_a.to_dict(),
            "fit_window_contact_12step_block_xy_rmse_cm": diag_a["contact_12step_block_xy_rmse_cm"],
            "fit_window_contact_12step_block_yaw_rmse_deg": diag_a["contact_12step_block_yaw_rmse_deg"],
            "heldout_eval_on_b": val_a_on_b,
        },
        "fold_b_fit_on_b": {
            "params": params_b.to_dict(),
            "fit_window_contact_12step_block_xy_rmse_cm": diag_b["contact_12step_block_xy_rmse_cm"],
            "fit_window_contact_12step_block_yaw_rmse_deg": diag_b["contact_12step_block_yaw_rmse_deg"],
            "heldout_eval_on_a": val_b_on_a,
        },
        "summary": {
            "mean_fit_window_12step_block_xy_rmse_cm": _avg(
                diag_a["contact_12step_block_xy_rmse_cm"], diag_b["contact_12step_block_xy_rmse_cm"]
            ),
            "mean_heldout_12step_block_xy_rmse_cm": _avg(
                val_a_on_b["contact_12step_block_xy_rmse_cm"], val_b_on_a["contact_12step_block_xy_rmse_cm"]
            ),
            "mean_fit_window_12step_block_yaw_rmse_deg": _avg(
                diag_a["contact_12step_block_yaw_rmse_deg"], diag_b["contact_12step_block_yaw_rmse_deg"]
            ),
            "mean_heldout_12step_block_yaw_rmse_deg": _avg(
                val_a_on_b["contact_12step_block_yaw_rmse_deg"], val_b_on_a["contact_12step_block_yaw_rmse_deg"]
            ),
            "mean_heldout_5step_pusher_rmse_cm": _avg(
                val_a_on_b["free_space_5step_pusher_rmse_cm"], val_b_on_a["free_space_5step_pusher_rmse_cm"]
            ),
        },
        "parameter_stability": stability,
    }


def fit_physics_params(
    trajectories: Sequence[CalibrationTrajectory],
    init_params: PhysicsParams | None = None,
) -> tuple[PhysicsParams, dict[str, Any]]:
    """Two-stage non-privileged parameter fitting strictly from ``(poses, deltas)``.

    Stage 1 optimizes the scalar ``action_gain`` via bounded 1-D search on 5-step free-space
    pusher motion windows while holding ``pusher_kp`` (``9960.0``) and ``pusher_damping``
    (``100.0``) fixed at their nominal PD servo prior values. Rationale: on short constant-delta
    free-space windows, steady-state pusher displacement depends on the product
    ``(pusher_kp / pusher_damping) * action_gain``; fixing the nominal servo bandwidth eliminates
    this structural collinearity and cleanly isolates the command-gain multiplier.

    Stage 2 holds the Stage 1 pusher parameters fixed and jointly optimizes a 6-D vector of
    **effective fitted model parameters** (``block_lin_friction``, ``block_lin_damping``,
    ``block_ang_friction``, ``block_ang_damping``, ``contact_mu``, ``mass_ratio``; with
    ``contact_compliance`` held fixed at its prior value) on 12-step contact-rich rollout windows
    via multi-start Nelder-Mead. Because these six parameters are jointly fitted to minimize
    multi-step rollout error rather than independently identified, they should be interpreted as
    effective simulator parameters rather than uniquely identified physical constants.
    """
    base = init_params or PRIOR_PARAMS
    free_w = _select_free_space_windows(trajectories, window=5)
    contact_w = _select_contact_windows(trajectories, window=12)

    # --- Stage 1: Free-space pusher action-gain identification (1-D bounded global fit) ---
    fit_kp = base.pusher_kp
    fit_cp = base.pusher_damping
    if free_w:
        f_init, f_acts, f_obs = _pack_windows(trajectories, free_w, steps=5)
        f_obs_p = f_obs[:, :, 0:2]

        def stage1_loss(gain: float) -> float:
            p = PhysicsParams(
                action_gain=float(gain),
                pusher_kp=fit_kp,
                pusher_damping=fit_cp,
                block_lin_friction=base.block_lin_friction,
                block_lin_damping=base.block_lin_damping,
                block_ang_friction=base.block_ang_friction,
                block_ang_damping=base.block_ang_damping,
                contact_mu=base.contact_mu,
                mass_ratio=base.mass_ratio,
                contact_compliance=base.contact_compliance,
            )
            pred_p = _rollout_packed_batch(f_init, f_acts, p)[:, :, 0:2]
            diff = pred_p - f_obs_p
            return float(np.mean(np.sum(diff * diff, axis=2)))

        res1 = minimize_scalar(stage1_loss, bounds=(0.1, 2.5), method="bounded", options={"xatol": 1e-4})
        fit_gain = float(res1.x)
        stage1_rmse_m = math.sqrt(max(0.0, float(res1.fun)))
    else:
        fit_gain = base.action_gain
        stage1_rmse_m = float("nan")

    # --- Stage 2: Contact & tabletop friction/damping parameters (vectorized) ---
    def unpack_stage2(z: np.ndarray) -> PhysicsParams:
        return PhysicsParams(
            action_gain=fit_gain,
            pusher_kp=fit_kp,
            pusher_damping=fit_cp,
            block_lin_friction=float(np.exp(np.clip(z[0], math.log(0.2), math.log(60.0)))),
            block_lin_damping=float(np.exp(np.clip(z[1], math.log(0.2), math.log(80.0)))),
            block_ang_friction=float(np.exp(np.clip(z[2], math.log(0.5), math.log(150.0)))),
            block_ang_damping=float(np.exp(np.clip(z[3], math.log(0.2), math.log(100.0)))),
            contact_mu=float(np.exp(np.clip(z[4], math.log(0.02), math.log(1.5)))),
            mass_ratio=float(np.exp(np.clip(z[5], math.log(0.03), math.log(1.5)))),
            contact_compliance=base.contact_compliance,
        )

    if contact_w:
        c_init, c_acts, c_obs = _pack_windows(trajectories, contact_w, steps=12)

        def stage2_loss(z: np.ndarray) -> float:
            p = unpack_stage2(z)
            pred = _rollout_packed_batch(c_init, c_acts, p)
            dp = pred[:, :, 0:2] - c_obs[:, :, 0:2]
            dt_xy = pred[:, :, 2:4] - c_obs[:, :, 2:4]
            dcs = pred[:, :, 4:6] - c_obs[:, :, 4:6]
            per_step = np.sum(dt_xy * dt_xy, axis=2) + (0.06**2) * np.sum(dcs * dcs, axis=2) + 0.25 * np.sum(dp * dp, axis=2)
            return float(np.mean(per_step))

        best2 = None
        for scale in (0.35, 1.0, 2.8):
            z0 = np.array(
                [
                    math.log(max(0.25, base.block_lin_friction * scale)),
                    math.log(max(0.25, base.block_lin_damping * scale)),
                    math.log(max(0.6, base.block_ang_friction * scale)),
                    math.log(max(0.25, base.block_ang_damping * scale)),
                    math.log(base.contact_mu),
                    math.log(base.mass_ratio),
                ],
                dtype=np.float64,
            )
            r2 = minimize(
                stage2_loss,
                z0,
                method="Nelder-Mead",
                options={"maxiter": 220, "xatol": 1.5e-2, "fatol": 1e-8},
            )
            if best2 is None or r2.fun < best2.fun:
                best2 = r2
        assert best2 is not None
        fitted = unpack_stage2(best2.x)
        stage2_loss_val = float(best2.fun)

        pred_final = _rollout_packed_batch(c_init, c_acts, fitted)
        xy_err = np.linalg.norm(pred_final[:, :, 2:4] - c_obs[:, :, 2:4], axis=2)
        pyaw = np.arctan2(pred_final[:, :, 5], pred_final[:, :, 4])
        oyaw = np.arctan2(c_obs[:, :, 5], c_obs[:, :, 4])
        yaw_err = np.abs(np.arctan2(np.sin(pyaw - oyaw), np.cos(pyaw - oyaw)))
        xy_rmse_cm: float | None = round(float(np.sqrt(np.mean(xy_err * xy_err))) * 100.0, 4)
        yaw_rmse_deg: float | None = round(float(math.degrees(np.sqrt(np.mean(yaw_err * yaw_err)))), 4)
    else:
        fitted = PhysicsParams(
            action_gain=fit_gain,
            pusher_kp=fit_kp,
            pusher_damping=fit_cp,
            block_lin_friction=base.block_lin_friction,
            block_lin_damping=base.block_lin_damping,
            block_ang_friction=base.block_ang_friction,
            block_ang_damping=base.block_ang_damping,
            contact_mu=base.contact_mu,
            mass_ratio=base.mass_ratio,
            contact_compliance=base.contact_compliance,
        )
        stage2_loss_val = float("nan")
        xy_rmse_cm = None
        yaw_rmse_deg = None

    diagnostics = {
        "n_trajectories": len(trajectories),
        "n_transitions": int(sum(len(t.deltas) for t in trajectories)),
        "seeds": sorted({t.seed for t in trajectories}),
        "policies": sorted({t.policy_name for t in trajectories}),
        "n_free_space_windows": len(free_w),
        "n_contact_windows": len(contact_w),
        "fixed_prior_parameters": {
            "pusher_kp": fit_kp,
            "pusher_damping": fit_cp,
            "contact_compliance": base.contact_compliance,
        },
        "stage1_fitted_parameters": ["action_gain"],
        "stage2_effective_fitted_parameters": [
            "block_lin_friction",
            "block_lin_damping",
            "block_ang_friction",
            "block_ang_damping",
            "contact_mu",
            "mass_ratio",
        ],
        "fitting_window_note": (
            "RMSE values below are in-sample fitting-window diagnostics; see heldout_validation "
            "for independent disjoint-seed validation within the calibration-only custom seeds."
        ),
        "stage1_free_space_pusher_rmse_cm": round(stage1_rmse_m * 100.0, 4) if math.isfinite(stage1_rmse_m) else None,
        "stage2_contact_loss": round(stage2_loss_val, 8) if math.isfinite(stage2_loss_val) else None,
        "contact_12step_block_xy_rmse_cm": xy_rmse_cm,
        "contact_12step_block_yaw_rmse_deg": yaw_rmse_deg,
        "params_sha256": fitted.sha256(),
    }
    return fitted, diagnostics


def load_calibrated_params(condition: str, params_path: Path | str | None = None) -> PhysicsParams:
    """Load calibrated ``PhysicsParams`` for ``condition`` from JSON (or env-var override)."""
    env_override = os.environ.get("MODO_PHASE1_PARAMS_PATH")
    path = Path(params_path or env_override or DEFAULT_CALIBRATED_PARAMS_PATH)
    if not path.exists():
        if condition == "nominal":
            return PRIOR_PARAMS
        raise FileNotFoundError(
            f"Calibrated Phase 1 parameters file not found at {path}; "
            "run calibration via benchmarks/phase1_intervention_ranking.py first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if condition not in data.get("conditions", {}):
        raise KeyError(f"Condition {condition!r} missing from {path}")
    return PhysicsParams.from_dict(data["conditions"][condition]["params"])


# ---------------------------------------------------------------------------
# Zero-arg WorldModelAPI entry points for load_world_model("module:Class")
# ---------------------------------------------------------------------------

class ExecNominalWorldModel(ExecutablePushTWorldModel):
    """Fixed nominal executable baseline: nominal parameters kept strictly fixed across all conditions."""

    def __init__(self) -> None:
        super().__init__(params=load_calibrated_params("nominal"), name="exec_nominal", state_context=False)


class ExecNominalStateWorldModel(ExecutablePushTWorldModel):
    """Separate ``--track mixed-state`` ablation for ``exec_nominal`` (wrapped with ``StateContext``)."""

    def __init__(self) -> None:
        super().__init__(params=load_calibrated_params("nominal"), name="exec_nominal", state_context=True)


def _sysid_condition_from_env() -> str:
    cond = os.environ.get("MODO_PHASE1_SYSID_CONDITION")
    if not cond:
        raise ValueError(
            "MODO_PHASE1_SYSID_CONDITION must be set (or use ExecSysIDNominal/Slippery/Sticky/ActionGain0p5)."
        )
    return cond


class ExecSysIDWorldModel(ExecutablePushTWorldModel):
    """Condition-specific sysid executable baseline (reads condition params from calibration JSON)."""

    def __init__(self, condition: str | None = None, state_context: bool = False) -> None:
        cond = condition or _sysid_condition_from_env()
        super().__init__(params=load_calibrated_params(cond), name="exec_sysid", state_context=state_context)


class ExecSysIDNominalWorldModel(ExecSysIDWorldModel):
    def __init__(self) -> None:
        super().__init__(condition="nominal", state_context=False)


class ExecSysIDSlipperyWorldModel(ExecSysIDWorldModel):
    def __init__(self) -> None:
        super().__init__(condition="slippery", state_context=False)


class ExecSysIDStickyWorldModel(ExecSysIDWorldModel):
    def __init__(self) -> None:
        super().__init__(condition="sticky", state_context=False)


class ExecSysIDActionGain0p5WorldModel(ExecSysIDWorldModel):
    def __init__(self) -> None:
        super().__init__(condition="action_gain_0p5", state_context=False)


class ExecSysIDNominalStateWorldModel(ExecSysIDWorldModel):
    def __init__(self) -> None:
        super().__init__(condition="nominal", state_context=True)


class ExecSysIDSlipperyStateWorldModel(ExecSysIDWorldModel):
    def __init__(self) -> None:
        super().__init__(condition="slippery", state_context=True)


class ExecSysIDStickyStateWorldModel(ExecSysIDWorldModel):
    def __init__(self) -> None:
        super().__init__(condition="sticky", state_context=True)


class ExecSysIDActionGain0p5StateWorldModel(ExecSysIDWorldModel):
    def __init__(self) -> None:
        super().__init__(condition="action_gain_0p5", state_context=True)


SYSID_SPEC_BY_CONDITION: dict[str, str] = {
    "nominal": "benchmarks.phase1_exec_world_model:ExecSysIDNominalWorldModel",
    "slippery": "benchmarks.phase1_exec_world_model:ExecSysIDSlipperyWorldModel",
    "sticky": "benchmarks.phase1_exec_world_model:ExecSysIDStickyWorldModel",
    "action_gain_0p5": "benchmarks.phase1_exec_world_model:ExecSysIDActionGain0p5WorldModel",
}

SYSID_STATE_SPEC_BY_CONDITION: dict[str, str] = {
    "nominal": "state:benchmarks.phase1_exec_world_model:ExecSysIDNominalStateWorldModel",
    "slippery": "state:benchmarks.phase1_exec_world_model:ExecSysIDSlipperyStateWorldModel",
    "sticky": "state:benchmarks.phase1_exec_world_model:ExecSysIDStickyStateWorldModel",
    "action_gain_0p5": "state:benchmarks.phase1_exec_world_model:ExecSysIDActionGain0p5StateWorldModel",
}


__all__ = [
    "CALIBRATION_CUSTOM_SEEDS",
    "CALIBRATION_EPISODES_PER_CONDITION",
    "CALIBRATION_FINGERPRINT_SCHEMA",
    "CALIBRATION_HORIZON",
    "CALIBRATION_POLICY_SPECS",
    "CALIBRATION_SOURCE_FILES",
    "CALIBRATION_TRANSITIONS_PER_CONDITION",
    "CalibrationTrajectory",
    "DEFAULT_CALIBRATED_PARAMS_PATH",
    "ExecNominalStateWorldModel",
    "ExecNominalWorldModel",
    "ExecSysIDActionGain0p5StateWorldModel",
    "ExecSysIDActionGain0p5WorldModel",
    "ExecSysIDNominalStateWorldModel",
    "ExecSysIDNominalWorldModel",
    "ExecSysIDSlipperyStateWorldModel",
    "ExecSysIDSlipperyWorldModel",
    "ExecSysIDStickyStateWorldModel",
    "ExecSysIDStickyWorldModel",
    "ExecSysIDWorldModel",
    "ExecutablePushTWorldModel",
    "PRIOR_PARAMS",
    "PhysicsParams",
    "SYSID_SPEC_BY_CONDITION",
    "SYSID_STATE_SPEC_BY_CONDITION",
    "assert_calibration_seeds_disjoint",
    "collect_calibration_trajectories",
    "compute_calibration_fingerprint",
    "evaluate_heldout_calibration_validation",
    "fit_physics_params",
    "load_calibrated_params",
    "validate_calibration_artifact",
]
