# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Dev and locked test start states.

Tuning choices (data mix, model size, velocity mode, thresholds) were made on the benchmark's default start
states from 200000, the same states the results were reported on. From now on:

* ``dev`` start states begin at 200000 (the historical default) and are used for tuning and pilots;
* ``test`` start states begin at 900000 and are opened only for a paper run. Every use is appended, with its
  reason, to research/results/TEST_SEED_LOG.md, so a reader can see how often the test set was looked at.

Without ``--split`` the scripts behave as before (``--first-seed`` decides).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import subprocess

DEV_FIRST_SEED = 200_000
TEST_FIRST_SEED = 900_000
SPLITS = {"dev": DEV_FIRST_SEED, "test": TEST_FIRST_SEED}
# Optional out-of-distribution split (issue #149): its own seed range, used together with the environment
# option ``reset_mode="wide"``. It is not in ``SPLITS`` because ``--split`` alone would keep the default reset;
# a caller asks for it explicitly with ``ood_env_kwargs()``.
OOD_FIRST_SEED = 600_000
OOD_SPLITS: dict[str, tuple[int, dict[str, str]]] = {"ood": (OOD_FIRST_SEED, {"reset_mode": "wide"})}


def ood_env_kwargs(split: str = "ood") -> dict:
    """First start state and ``gym.make`` keyword arguments of an out-of-distribution split."""
    if split not in OOD_SPLITS:
        raise ValueError(f"unknown out-of-distribution split {split!r}; choose from {sorted(OOD_SPLITS)}")
    first_seed, env_kwargs = OOD_SPLITS[split]
    return {"first_seed": first_seed, **env_kwargs}
TEST_LOG = Path(__file__).resolve().parents[2] / "research" / "results" / "TEST_SEED_LOG.md"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=5).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def resolve_first_seed(split: str | None, first_seed: int, reason: str | None = None, label: str = "",
                       log_path: Path | None = None) -> int:
    """First start state for ``split`` (``None`` keeps ``first_seed``).

    ``split="test"`` needs a ``reason`` and appends one line (date, label, reason, commit) to the test-seed log.
    """
    if split is None:
        return first_seed
    if split not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}, got {split!r}")
    if split == "test":
        if not reason:
            raise ValueError("the locked test start states need --log-test-use \"<reason>\"; they are opened only for "
                             "a paper run, and every use is logged")
        path = log_path or TEST_LOG
        new = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            if new:
                f.write("# Uses of the locked test start states (from 900000)\n\n| Date (UTC) | Run | Reason | Commit |\n"
                        "| --- | --- | --- | --- |\n")
            f.write(f"| {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} | {label or '-'} | "
                    f"{reason.replace('|', '/')} | {_commit()} |\n")
    return SPLITS[split]


# Default number of start states checked in each split by ``seed_overlaps``: more than any track uses.
LEAK_CHECK_STARTS = 1000


def _ranges(values: list[int]) -> list[tuple[int, int]]:
    """Sorted integers -> inclusive (first, last) runs."""
    out: list[tuple[int, int]] = []
    for v in values:
        if out and v == out[-1][1] + 1:
            out[-1] = (out[-1][0], v)
        else:
            out.append((v, v))
    return out


def seed_overlaps(seeds, dev_starts: int = LEAK_CHECK_STARTS,
                  test_starts: int = LEAK_CHECK_STARTS) -> dict[str, list[tuple[int, int]]]:
    """Reset seeds of training data that are also benchmark start states.

    Returns ``{"dev": [...], "test": [...]}``, each a list of inclusive (first, last) runs of overlapping seeds,
    checked against the first ``dev_starts`` dev start states (from 200000) and the first ``test_starts`` locked
    test start states (from 900000). Empty lists mean no leakage.
    """
    s = sorted({int(x) for x in seeds})
    lo_d, lo_t = DEV_FIRST_SEED, TEST_FIRST_SEED
    return {"dev": _ranges([x for x in s if lo_d <= x < lo_d + dev_starts]),
            "test": _ranges([x for x in s if lo_t <= x < lo_t + test_starts])}
