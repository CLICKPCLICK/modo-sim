# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Every stored result on the locked test start states has a matching line in TEST_SEED_LOG.md.

The lock in modo_sim.bench.splits writes the log when a run opens the test states; this test checks the other
direction: no result that used them is committed without its log line, its reason and the same commit, and no
``unlocked-test`` result (made with MODO_ALLOW_TEST_SEEDS=1, never official) is committed at all.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from modo_sim.bench.splits import TEST_FIRST_SEED, TEST_LAST_SEED

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"


def _log_rows() -> dict[str, tuple[str, str]]:
    rows = {}
    for line in (RESULTS / "TEST_SEED_LOG.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 4 or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", cells[0]):
            continue
        for path in re.findall(r"`([^`]+\.json)`", cells[1]):
            rows[path] = (cells[2], cells[3])
    return rows


def _test_results():
    for f in sorted(RESULTS.rglob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        s = d.get("summary") if isinstance(d, dict) else None
        if not isinstance(s, dict):
            continue
        first, n = s.get("first_seed"), s.get("seeds")
        on_test = isinstance(first, int) and isinstance(n, int) and first <= TEST_LAST_SEED and first + n > TEST_FIRST_SEED
        if on_test or s.get("split") in ("test", "unlocked-test"):
            yield f.relative_to(RESULTS).as_posix(), s


def test_log_is_readable():
    assert _log_rows(), "no rows parsed from TEST_SEED_LOG.md"


def test_every_test_result_is_logged_with_reason_and_commit():
    log = _log_rows()
    found = list(_test_results())
    assert found, "expected the logged test runs (88b-88d, 89b, 89g) to be found"
    for path, s in found:
        assert s.get("split") == "test", f"{path}: split is {s.get('split')!r}; unlocked-test results are not official"
        assert path in log, f"{path} used the locked test start states but has no line in TEST_SEED_LOG.md"
        reason, commit = log[path]
        assert reason, f"{path}: empty reason in TEST_SEED_LOG.md"
        full = s.get("git_commit") or ""
        assert full.startswith(commit), f"{path}: log commit {commit} differs from the result's {full[:12]}"
