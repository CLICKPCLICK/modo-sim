# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""ArmnetBench v0.1 (Selvaraj, Uttini and Kuosmanen, arXiv:2607.24481) in LeRobot v3 format."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from modo_sim.real.lerobot import ColumnMap, _episode_meta, _load_lerobot, read_info
from modo_sim.real.records import RealEpisode

SOURCES = {6: "armnet/armnetbench_v01_lerobot_so101", 12: "armnet/armnetbench_v01_lerobot_bimanual_so101"}
CITATION = ("Selvaraj, Uttini and Kuosmanen, ArmnetBench v0.1: Parallel Real-World Evaluation of "
            "Manipulation Policies on a Low-Cost Arm Farm, arXiv:2607.24481 (2026)")


def load_armnetbench(root: str | Path, *, task: str | None = None, episodes: Iterable[int] | None = None,
                      include_demos: bool = False, videos: bool = False) -> list[RealEpisode]:
    """Read a local single-arm or bimanual release. No video files are opened.

    Select by exact task instruction and/or episode indices in this release. By default all policy
    runs (including extra runs outside the paper) are eligible. Set include_demos for teleoperated
    references. videos adds file and timestamp references only. The policy_id identifies a checkpoint,
    while metadata contains the policy family and the original three-way human label.
    """
    root = Path(root)
    info = read_info(root)
    shape = info["features"]["observation.state"]["shape"]
    if shape not in ([6], [12]) or info["features"]["action"]["shape"] != shape:
        raise ValueError("expected matching SO-101 state and action vectors of length 6 or 12")
    cmap = ColumnMap(source=SOURCES[shape[0]], robot="so-101", licence="Apache-2.0", citation=CITATION)
    meta = _episode_meta(root)
    if not meta:
        raise ValueError("ArmnetBench requires LeRobot v3 metadata under meta/episodes")
    wanted = set(meta if episodes is None else episodes)
    if missing := wanted - meta.keys():
        raise ValueError(f"missing metadata for episode {min(missing)}")
    selected = set()
    for index in wanted:
        row = meta[index]
        if len(row["tasks"]) != 1:
            raise ValueError(f"expected a single instruction for episode {index}")
        if task is not None and task != row["tasks"][0]:
            continue
        if row["policy_type"] == "teleoperated" and not include_demos:
            continue
        label = row["success_class"]
        if label not in ("successful", "suboptimal", "failure") or row["success"] != int(label == "successful"):
            raise ValueError(f"unknown or inconsistent ArmnetBench outcome for episode {index}")
        if not row["policy_type"] or (row["policy_type"] != "teleoperated" and not row["policy_repo_id"]):
            raise ValueError(f"missing ArmnetBench policy for episode {index}")
        selected.add(index)
    if not selected:
        return []

    records = _load_lerobot(root, cmap, selected, videos, info, meta)
    for record in records:
        index = record.metadata["dataset_episode"]
        row = meta[index]
        if record.metadata["frames"] != row["length"]:
            raise ValueError(f"incomplete frames for episode {index}")
        record.task = record.metadata["tasks"][0]
        record.policy_id = row["policy_repo_id"] or None
        record.success = row["success_class"] == "successful"
        record.metadata.update(policy_type=row["policy_type"], success_class=row["success_class"])
        selected.remove(index)
    if selected:
        raise ValueError(f"missing frames for episode {min(selected)}")
    return records
