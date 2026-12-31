# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Does one friction calibration transfer across shapes and mass layouts? Omnipush, leave one family out (#410).

For each object family (``--families``: a JSON map from object to family, e.g. by shape or by where the weights
sit), the block-table friction is fitted on all *other* families by a grid search that minimises the mean
final-pose error of MuJoCo replays (``benchmarks/push_noise_floor.PushSim``: each push's recorded tip path
replayed against the object's recorded start pose), then the held-out family is scored with that friction and
with its own best friction. The gap between the two is the cost of transferring the calibration.

Object geometry comes from ``--footprints``, a JSON map from object to a convex polygon of ``[x, y]`` vertices
(m) about the object centre, made from the dataset's CAD files or top-down views; ``--mass`` gives one mass, or
``--masses`` a JSON map per object. Omnipush is not redistributed: download it from the dataset page.

    python benchmarks/omnipush_transfer.py --data omnipush/abs --families families.json \\
        --footprints footprints.json --masses masses.json --out omnipush_transfer.json

No result of this script is committed; the full run is done separately with the downloaded data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from modo_sim.real.omnipush import family_map, load_folder  # noqa: E402
from push_noise_floor import PushSim  # noqa: E402

FRICTIONS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def pose_error(pred: Sequence[float], real: Sequence[float]) -> tuple[float, float]:
    """Position (m) and yaw (rad) error of a final relative pose."""
    dth = np.arctan2(np.sin(pred[2] - real[2]), np.cos(pred[2] - real[2]))
    return float(np.hypot(pred[0] - real[0], pred[1] - real[1])), float(abs(dth))


def replay_errors(episodes: list, footprints: Mapping[str, Any], masses: Mapping[str, float] | float,
                  frictions: Sequence[float] = FRICTIONS) -> dict[float, dict[str, list[float]]]:
    """Per friction, per episode position error (m), from one MuJoCo scene per (object, friction)."""
    out: dict[float, dict[str, list[float]]] = {f: {} for f in frictions}
    by_obj: dict[str, list] = {}
    for e in episodes:
        by_obj.setdefault(e.metadata["object"], []).append(e)
    for obj, eps in by_obj.items():
        if obj not in footprints:
            raise ValueError(f"no footprint for object {obj!r}")
        mass = masses[obj] if isinstance(masses, Mapping) else float(masses)
        for f in frictions:
            sim = PushSim(mass=mass, friction=f, footprint=footprints[obj])
            out[f].setdefault(obj, [])
            for e in eps:
                pred = sim.replay(e.observations["obj_pose"][0, 1:4], e.observations["tip_pose"])
                out[f][obj].append(pose_error(pred, e.final_pose)[0])
    return out


def leave_one_family_out(episodes: list, errors: dict[float, dict[str, list[float]]]) -> dict[str, Any]:
    fam_of = {e.metadata["object"]: e.metadata["family"] for e in episodes}
    families = sorted(set(fam_of.values()))
    frictions = sorted(errors)

    def mean_err(f: float, fams: set[str]) -> float:
        v = [x for obj, xs in errors[f].items() if fam_of[obj] in fams for x in xs]
        return float(np.mean(v)) if v else float("nan")

    rows = {}
    for held in families:
        others = set(families) - {held}
        if not others:
            raise ValueError("leave one family out needs at least two families")
        fitted = min(frictions, key=lambda f: mean_err(f, others))
        own = min(frictions, key=lambda f: mean_err(f, {held}))
        rows[held] = {"objects": sorted(o for o, fa in fam_of.items() if fa == held),
                      "friction_fitted_on_others": fitted, "error_cm_transfer": 100 * mean_err(fitted, {held}),
                      "friction_own_best": own, "error_cm_own_best": 100 * mean_err(own, {held})}
        rows[held]["transfer_gap_cm"] = rows[held]["error_cm_transfer"] - rows[held]["error_cm_own_best"]
    return {"frictions": frictions, "families": rows}


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs the downloaded dataset
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--families", type=Path, required=True)
    p.add_argument("--footprints", type=Path, required=True)
    p.add_argument("--masses", type=Path)
    p.add_argument("--mass", type=float, default=0.3)
    p.add_argument("--max-per-object", type=int)
    p.add_argument("--out", type=Path, default=Path("omnipush_transfer.json"))
    a = p.parse_args(argv)
    eps = load_folder(a.data, family_map(a.families), a.max_per_object)
    fp = json.loads(a.footprints.read_text())
    masses = json.loads(a.masses.read_text()) if a.masses else a.mass
    res = leave_one_family_out(eps, replay_errors(eps, fp, masses))
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for fam, r in res["families"].items():
        print(f"{fam}: transfer {r['error_cm_transfer']:.2f} cm, own best {r['error_cm_own_best']:.2f} cm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
