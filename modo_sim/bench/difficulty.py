# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Difficulty levels of the Push-T mixed track (issue #437): easy, medium and hard sets of dev start states.

The sets are computed from committed oracle results by ``benchmarks/difficulty_subsets.py`` and shipped as
``difficulty_subsets.json`` next to this module. ``modo-eval --track mixed --difficulty hard`` scores a model on
the hard set only; the level and its start states are recorded in the result summary. How the levels are defined:
docs/benchmark/difficulty.md.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

LEVELS = ("easy", "medium", "hard")
_FILE = Path(__file__).with_name("difficulty_subsets.json")

__all__ = ["LEVELS", "difficulty_seeds", "difficulty_table"]


@functools.lru_cache(maxsize=1)
def difficulty_table() -> dict[str, Any]:
    """The shipped difficulty definition: levels, policies, source result and per-level summary."""
    return json.loads(_FILE.read_text(encoding="utf-8"))


def difficulty_seeds(level: str) -> list[int]:
    """The start states of ``level`` (``easy``, ``medium`` or ``hard``), sorted."""
    if level not in LEVELS:
        raise ValueError(f"difficulty must be one of {', '.join(LEVELS)}, got {level!r}")
    return list(difficulty_table()["levels"][level])
