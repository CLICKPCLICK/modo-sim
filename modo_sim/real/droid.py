# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""A real counterpart for pick-and-place: DROID episodes with success labels, as :class:`RealEpisode` (#419).

Modo's pick-and-place task has no real anchor. Of the public real-robot datasets with per-episode outcomes, DROID
(Khazatsky et al., "DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset", RSS 2024; CC BY 4.0) fits
best: one robot (Franka Panda with a parallel gripper), tens of thousands of episodes, many of them picking an
object and placing it somewhere, and the raw release keeps successful and failed episodes apart (``success/`` and
``failure/`` folders). The candidates weighed are listed in ``docs/benchmark/real.md``.

This module reads DROID in the LeRobot layout (any local copy, e.g. a ``lerobot/droid_100`` download or a
conversion of one ``success/`` or ``failure/`` folder) with :func:`modo_sim.real.lerobot.load_lerobot`, keeps the
pick-and-place episodes by their task text and sets each episode's outcome:

* ``outcome="success"`` or ``"failure"`` when the whole copy comes from one of the two folders;
* ``outcome="column"`` to read a per-frame boolean success column (``success_column``), when the copy has one.

Some conversions drop the failure flag (a review of ``lerobot/droid_100`` found unmarked failures), so the loader
never guesses an outcome: with neither an outcome nor a column it refuses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from modo_sim.real.lerobot import ColumnMap, load_lerobot
from modo_sim.real.records import RealEpisode

SOURCE = "droid"
LICENCE = "CC BY 4.0"
CITATION = ("Khazatsky, Pertsch et al., DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset, RSS 2024 "
            "(arXiv 2403.12945)")
PICK_PLACE_WORDS = ("pick", "place", "put", "move")

__all__ = ["CITATION", "LICENCE", "PICK_PLACE_WORDS", "SOURCE", "is_pick_place", "load_droid"]


def is_pick_place(tasks: Sequence[str], words: Sequence[str] = PICK_PLACE_WORDS) -> bool:
    """True when any task text of the episode contains one of ``words`` (case-insensitive, whole words)."""
    import re

    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.I)
    return any(pat.search(str(t)) for t in tasks)


def load_droid(root: str | Path, outcome: str, state: str = "observation.state", action: str = "action",
               success_column: str = "next.success", words: Sequence[str] = PICK_PLACE_WORDS,
               keep_all_tasks: bool = False) -> list[RealEpisode]:
    """Pick-and-place episodes of a local DROID copy in the LeRobot layout, each with its outcome."""
    if outcome not in ("success", "failure", "column"):
        raise ValueError("outcome must be 'success', 'failure' (the whole copy is one folder) or 'column'")
    cmap = ColumnMap(source=SOURCE, robot="Franka Panda, parallel gripper", task="pick-and-place", licence=LICENCE,
                     citation=CITATION, state=state, action=action, reward=None,
                     success=success_column if outcome == "column" else None)
    eps = load_lerobot(root, cmap)
    out = []
    for e in eps:
        tasks = e.metadata.get("tasks", [])
        if not keep_all_tasks and not is_pick_place(tasks, words):
            continue
        if outcome != "column":
            e.success = outcome == "success"
        e.metadata["outcome_from"] = outcome if outcome != "column" else f"column {success_column}"
        out.append(e)
    return out
