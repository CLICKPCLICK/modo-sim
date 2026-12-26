# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Check that training data never starts from the benchmark's dev or locked test start states.

    python scripts/check_seed_leakage.py data/pusht_random data/pusht_expert
    python scripts/check_seed_leakage.py --seeds 0-999 700000-700099

Each folder is a dataset written by ``training/generate_dataset.py``; its ``metadata.json`` lists the episodes.
The reset seed of an episode is its ``seed``, or for expert-branch data (``branches_per_run`` in the metadata)
``seed // branches_per_run``. ``--seeds`` takes ranges ``a-b`` (inclusive) or single seeds. The seeds are
compared with the whole dev range (200000-599999) and the whole locked test range (900000-999999) by default;
``--dev-starts`` and ``--test-starts`` narrow the check to the first that many of each. Any overlap is printed with its ranges and the exit code is 1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modo_sim.bench.splits import LEAK_CHECK_STARTS, LEAK_CHECK_TEST_STARTS, seed_overlaps  # noqa: E402


def dataset_seeds(folder: str | Path) -> list[int]:
    """Reset seeds of a dataset folder, from its metadata.json."""
    meta = json.loads((Path(folder) / "metadata.json").read_text())
    per = int(meta.get("branches_per_run", 1))
    return sorted({int(e["seed"]) // per for e in meta.get("episodes", [])})


def parse_seeds(items: list[str]) -> list[int]:
    out: list[int] = []
    for it in items:
        if "-" in it.strip("-"):
            a, b = it.split("-", 1)
            out += range(int(a), int(b) + 1)
        else:
            out.append(int(it))
    return out


def report(name: str, seeds, dev_starts: int, test_starts: int) -> bool:
    """Print the overlaps of one seed set; True if there is any."""
    ov = seed_overlaps(seeds, dev_starts, test_starts)
    bad = False
    for split, runs in ov.items():
        if runs:
            bad = True
            text = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)
            print(f"LEAK  {name}: {sum(b - a + 1 for a, b in runs)} seeds are {split} start states ({text})")
    if not bad:
        print(f"ok    {name}: {len(set(seeds))} seeds, none in the dev or test start states")
    return bad


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; exit code 1 on any overlap."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("datasets", nargs="*", type=Path, help="dataset folders with a metadata.json")
    p.add_argument("--seeds", nargs="*", default=[], help="seed ranges a-b or single seeds")
    p.add_argument("--dev-starts", type=int, default=LEAK_CHECK_STARTS)
    p.add_argument("--test-starts", type=int, default=LEAK_CHECK_TEST_STARTS)
    a = p.parse_args(argv)
    if not a.datasets and not a.seeds:
        p.error("give dataset folders or --seeds")
    bad = False
    for d in a.datasets:
        bad |= report(str(d), dataset_seeds(d), a.dev_starts, a.test_starts)
    if a.seeds:
        bad |= report("--seeds", parse_seeds(a.seeds), a.dev_starts, a.test_starts)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
