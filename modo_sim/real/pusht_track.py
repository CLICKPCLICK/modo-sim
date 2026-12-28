# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The real Push-T track as a scored benchmark: fixed held-out episodes, per-window rows and bootstrap intervals.

``benchmarks/real_pusht_track.py`` scores a world model on the held-out windows of ``real_pusht_track.npz``
(``scripts/real2sim/dynamics/export_track.py``). This module holds what makes that a fixed, checkable track:

* the held-out episode list, stored in the repository (``benchmarks/splits/real_pusht_heldout.json``) with the
  SHA-256 of its episode list; :func:`load_heldout` refuses a list whose hash does not match, and
  :func:`check_windows` refuses a track file whose scored windows are not all in held-out episodes;
* :func:`build_result`, which writes a result in the layout of Fidelity results: a ``summary`` (what was run,
  the held-out list and its hash, and per horizon the median errors of the world model and the three references
  with 95% bootstrap intervals) and a ``windows`` array with one row per scored window;
* :func:`leaderboard_row`, the 1 s and 3 s T position error of the world model next to the three references.

Intervals resample held-out *episodes* (all windows of an episode together), because windows of one episode are
not independent.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HELDOUT_FILE = Path(__file__).resolve().parents[2] / "benchmarks" / "splits" / "real_pusht_heldout.json"
REFERENCES = ("still", "default", "fitted")
RESULT_KIND = "real_pusht_track"
RESULT_VERSION = 1


def episodes_sha256(episodes: Sequence[int]) -> str:
    """SHA-256 of a held-out list: the sorted episode ids as compact JSON (``[0,1,2]``)."""
    return hashlib.sha256(json.dumps(sorted(int(e) for e in episodes), separators=(",", ":")).encode()).hexdigest()


def heldout_rule(n_episodes: int, seed: int = 0, fraction: float = 0.3) -> list[int]:
    """The split rule of ``scripts/real2sim/dynamics/segments.py``: ``fraction`` of episodes ``0..n-1`` chosen
    with ``numpy.random.default_rng(seed)``. Used to make the stored list; the stored list is what counts."""
    rng = np.random.default_rng(seed)
    return sorted(int(e) for e in rng.choice(np.arange(n_episodes), int(fraction * n_episodes), replace=False))


def load_heldout(path: str | Path = HELDOUT_FILE) -> dict:
    """The stored held-out list, after checking its SHA-256."""
    d = json.loads(Path(path).read_text())
    eps = d.get("episodes")
    if not isinstance(eps, list) or not eps:
        raise ValueError(f"{path}: no episode list")
    if episodes_sha256(eps) != d.get("sha256"):
        raise ValueError(f"{path}: SHA-256 of the episode list does not match the stored one")
    return d


def check_windows(ep: np.ndarray, ks: Mapping[int, np.ndarray], heldout: Sequence[int]) -> dict[int, np.ndarray]:
    """Episode of every scored window, per horizon; raises if a window starts outside the held-out episodes or
    runs past the end of its episode."""
    held = {int(e) for e in heldout}
    ep = np.asarray(ep)
    out = {}
    for H, k in ks.items():
        k = np.asarray(k, int)
        if len(k) and (k.min() < 1 or k.max() + H >= len(ep)):
            raise ValueError(f"H={H}: window starts outside the track file")
        e = ep[k]
        bad = sorted({int(x) for x in e} - held)
        if bad:
            raise ValueError(f"H={H}: windows in episodes {bad[:10]} that are not in the held-out list; the track "
                             "file was not made with this split")
        if np.any(ep[k + H] != e):
            raise ValueError(f"H={H}: a window runs past the end of its episode")
        out[H] = e.astype(int)
    return out


def _median_errors(E: np.ndarray) -> tuple[float, float]:
    return float(np.median(E[:, 0]) * 100), float(np.degrees(np.median(E[:, 1])))


def episode_bootstrap(errors: Mapping[str, np.ndarray], episodes: np.ndarray, n_boot: int = 1000, seed: int = 0,
                      level: float = 0.95) -> dict[str, dict[str, list[float]]]:
    """Intervals for the median position error (cm) and yaw error (deg) of each entry, resampling episodes.

    ``errors[name]`` is ``(windows, 2)`` (position in m, yaw in rad) over the same windows, ``episodes`` the
    episode of each window. Every entry uses the same resamples, and so does the difference to the fitted physics
    (``minus_fitted_pos_cm``) when ``fitted`` is present.
    """
    episodes = np.asarray(episodes)
    uniq = np.unique(episodes)
    groups = [np.nonzero(episodes == u)[0] for u in uniq]
    rng = np.random.default_rng(seed)
    draws: dict[str, list[tuple[float, float]]] = {k: [] for k in errors}
    diff: dict[str, list[float]] = {k: [] for k in errors if k != "fitted"} if "fitted" in errors else {}
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        meds = {k: _median_errors(np.asarray(v)[idx]) for k, v in errors.items()}
        for k, m in meds.items():
            draws[k].append(m)
        for k in diff:
            diff[k].append(meds[k][0] - meds["fitted"][0])
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    out: dict[str, dict[str, list[float]]] = {}
    for k, v in draws.items():
        a = np.asarray(v)
        out[k] = {"pos_cm_median": [round(float(np.percentile(a[:, 0], lo)), 2), round(float(np.percentile(a[:, 0], hi)), 2)],
                  "yaw_deg_median": [round(float(np.percentile(a[:, 1], lo)), 2), round(float(np.percentile(a[:, 1], hi)), 2)]}
        if k in diff:
            d = np.asarray(diff[k])
            out[k]["minus_fitted_pos_cm"] = [round(float(np.percentile(d, lo)), 2), round(float(np.percentile(d, hi)), 2)]
    return out


def summarise(E: np.ndarray) -> dict:
    """Median and mean position error (cm) and median yaw error (deg); the layout of the existing track output."""
    E = np.asarray(E, np.float64)
    return {"n": int(len(E)), "pos_cm_median": round(float(np.median(E[:, 0]) * 100), 2),
            "pos_cm_mean": round(float(E[:, 0].mean() * 100), 2),
            "yaw_deg_median": round(float(np.degrees(np.median(E[:, 1]))), 2)}


def horizon_label(H: int) -> str:
    return f"{H / 10:g}s"


def build_result(world_model: str, track_name: str, track_sha256: str, heldout: Mapping[str, Any],
                 per_horizon: Mapping[int, Mapping[str, Any]], n_boot: int = 1000, seed: int = 0,
                 max_windows: int = 0, quality: Mapping[str, Any] | None = None) -> dict:
    """The result document.

    ``per_horizon[H]`` holds ``k`` (window start frames), ``episodes`` (their episodes), ``world_model`` (errors
    ``(n, 2)``) and ``still``/``default``/``fitted`` (the references' errors over the same windows). The
    top-level ``"1s"``/``"3s"`` blocks keep the layout the track script wrote before, for older readers.
    """
    summary: dict[str, Any] = {
        "kind": RESULT_KIND, "result_version": RESULT_VERSION, "world_model": world_model, "track": track_name,
        "track_sha256": track_sha256, "dataset": heldout.get("dataset"),
        "heldout_episodes": len(heldout["episodes"]), "heldout_sha256": heldout["sha256"],
        "bootstrap": {"unit": "episode", "n_boot": n_boot, "seed": seed, "level": 0.95},
        "max_windows": max_windows or None, "horizons": {}}
    if quality is not None:      # issue #490: data-quality report, and the episodes left out because of it
        summary["quality"] = dict(quality)
    out: dict[str, Any] = {"world_model": world_model, "track": track_name}
    rows = []
    for H, d in per_horizon.items():
        lab = horizon_label(H)
        errs = {"world_model": np.asarray(d["world_model"], np.float64),
                **{r: np.asarray(d[r], np.float64) for r in REFERENCES}}
        n = {len(v) for v in errs.values()} | {len(d["k"]), len(d["episodes"])}
        if len(n) != 1:
            raise ValueError(f"H={H}: world model, references, k and episodes differ in length")
        ci = episode_bootstrap(errs, np.asarray(d["episodes"]), n_boot=n_boot, seed=seed)
        block = {"world_model": summarise(errs["world_model"]),
                 **{f"ref_{r}": summarise(errs[r]) for r in REFERENCES}}
        out[lab] = block
        summary["horizons"][lab] = {
            "frames": int(H), "windows": int(len(d["k"])), "episodes": int(len(np.unique(d["episodes"]))),
            **{name: {**block[name], "ci95": ci["world_model" if name == "world_model" else name[4:]]}
               for name in block}}
        for i, (k, e) in enumerate(zip(d["k"], d["episodes"])):
            rows.append({"horizon": lab, "k": int(k), "episode": int(e),
                         **{f"{name}_pos_cm": round(float(errs[name][i, 0] * 100), 4) for name in errs},
                         **{f"{name}_yaw_deg": round(float(np.degrees(errs[name][i, 1])), 4) for name in errs}})
    return {"summary": summary, "leaderboard": leaderboard_row(summary), "windows": rows, **out}


def leaderboard_row(summary: Mapping[str, Any]) -> dict:
    """1 s and 3 s median T position error (cm) of the world model and the three references, with intervals."""
    row: dict[str, Any] = {"world_model": summary["world_model"]}
    for lab in ("1s", "3s"):
        h = summary["horizons"].get(lab)
        if h is None:
            continue
        for name, key in (("world_model", "world_model"), *((f"ref_{r}", r) for r in REFERENCES)):
            row[f"{key}_{lab}_pos_cm"] = h[name]["pos_cm_median"]
            row[f"{key}_{lab}_pos_cm_ci95"] = h[name]["ci95"]["pos_cm_median"]
    return row


def validate(doc: Mapping[str, Any]) -> list[str]:
    """Problems with a track result (empty list when it is well formed)."""
    p = []
    s = doc.get("summary")
    if not isinstance(s, dict) or s.get("kind") != RESULT_KIND:
        return ["summary.kind is not real_pusht_track"]
    for key in ("world_model", "track_sha256", "heldout_sha256", "horizons"):
        if key not in s:
            p.append(f"summary.{key} missing")
    rows = doc.get("windows")
    if not isinstance(rows, list):
        return p + ["windows missing"]
    for lab, h in s.get("horizons", {}).items():
        n = sum(1 for r in rows if r.get("horizon") == lab)
        if n != h.get("windows"):
            p.append(f"{lab}: {n} window rows but summary says {h.get('windows')}")
        for name in ("world_model", *(f"ref_{r}" for r in REFERENCES)):
            if name not in h or "ci95" not in h[name]:
                p.append(f"{lab}: {name} or its interval missing")
    return p
