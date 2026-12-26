# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Dev and locked test start states.

Tuning choices (data mix, model size, velocity mode, thresholds) were made on the benchmark's default start
states from 200000, the same states the results were reported on. From now on:

* ``dev`` start states begin at 200000 (the historical default) and are used for tuning and pilots;
* ``test`` start states begin at 900000 and are opened only for a paper run. Every use is appended, with its
  reason, to research/results/TEST_SEED_LOG.md, so a reader can see how often the test set was looked at.

The test range is technically locked, not only logged: start states from 900000 to 999999 are refused
unless ``--split test --log-test-use "<reason>"`` wrote a line to the log in the same process. This holds for
the scripts and for the Python API (``run_benchmark``, the pick-and-place ``run``), whatever ``--first-seed``
says. ``MODO_ALLOW_TEST_SEEDS=1`` lifts the lock for unit tests only; results made that way are labelled
``split: "unlocked-test"`` and are not official. Without ``--split``, ``--first-seed`` still chooses any other
start states, and the result is labelled ``dev`` (inside 200000-599999) or ``custom``.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
import subprocess

DEV_FIRST_SEED = 200_000
TEST_FIRST_SEED = 900_000
DEV_LAST_SEED = 599_999    # dev start states: 200000-599999 (the out-of-distribution split starts at 600000)
TEST_LAST_SEED = 999_999   # locked test start states: 900000-999999
UNLOCK_ENV = "MODO_ALLOW_TEST_SEEDS"
LOGGED_ENV = "MODO_TEST_USE_LOGGED"   # set by resolve_first_seed after logging, inherited by worker processes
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


_LOGGED_TEST_USES: set[int] = set()   # first seeds whose test use this process has logged


def touches_test(first_seed: int, n_seeds: int = 1) -> bool:
    """Whether start states ``first_seed`` .. ``first_seed + n_seeds - 1`` reach the locked test range."""
    return first_seed <= TEST_LAST_SEED and first_seed + max(1, n_seeds) - 1 >= TEST_FIRST_SEED


def _logged(first_seed: int, split: str | None) -> bool:
    return split == "test" and (first_seed in _LOGGED_TEST_USES or os.environ.get(LOGGED_ENV) == str(first_seed))


def split_label(first_seed: int, n_seeds: int, split: str | None = None) -> str:
    """``test``, ``dev``, ``custom`` or ``unlocked-test``: what a result's start states are."""
    if touches_test(first_seed, n_seeds):
        return "test" if _logged(first_seed, split) else "unlocked-test"
    last = first_seed + max(1, n_seeds) - 1
    return "dev" if DEV_FIRST_SEED <= first_seed and last <= DEV_LAST_SEED else "custom"


def check_seed_range(first_seed: int, n_seeds: int, split: str | None = None) -> str:
    """Refuse start states in the locked test range unless their use was logged; return the split label."""
    if touches_test(first_seed, n_seeds):
        if not _logged(first_seed, split) and os.environ.get(UNLOCK_ENV) != "1":
            raise ValueError(
                f"start states {first_seed}-{first_seed + n_seeds - 1} reach the locked test range "
                f"({TEST_FIRST_SEED}-{TEST_LAST_SEED}); open them only with --split test --log-test-use \"<reason>\", "
                f"which appends the use to {TEST_LOG.name}")
    return split_label(first_seed, n_seeds, split)


def resolve_first_seed(split: str | None, first_seed: int, reason: str | None = None, label: str = "",
                       log_path: Path | None = None, n_seeds: int = 1) -> int:
    """First start state for ``split`` (``None`` keeps ``first_seed``, outside the locked test range).

    ``split="test"`` needs a ``reason`` and appends one line (date, label, reason, commit) to the test-seed log;
    only then do the benchmark runners accept test start states in this process.
    """
    if split is None:
        check_seed_range(first_seed, n_seeds)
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
        _LOGGED_TEST_USES.add(SPLITS[split])
        os.environ[LOGGED_ENV] = str(SPLITS[split])
    return SPLITS[split]


# Default number of start states checked in each split by ``seed_overlaps``: the whole dev and test ranges.
LEAK_CHECK_STARTS = DEV_LAST_SEED - DEV_FIRST_SEED + 1
LEAK_CHECK_TEST_STARTS = TEST_LAST_SEED - TEST_FIRST_SEED + 1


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
                  test_starts: int = LEAK_CHECK_TEST_STARTS) -> dict[str, list[tuple[int, int]]]:
    """Reset seeds of training data that are also benchmark start states.

    Returns ``{"dev": [...], "test": [...]}``, each a list of inclusive (first, last) runs of overlapping seeds,
    checked by default against the whole dev range (200000-599999) and the whole locked test range
    (900000-999999); ``dev_starts`` and ``test_starts`` narrow the check to the first that many of each. Empty lists mean no leakage.
    """
    s = sorted({int(x) for x in seeds})
    lo_d, lo_t = DEV_FIRST_SEED, TEST_FIRST_SEED
    return {"dev": _ranges([x for x in s if lo_d <= x < lo_d + dev_starts]),
            "test": _ranges([x for x in s if lo_t <= x < lo_t + test_starts])}
