# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The static leaderboard page matches the result files (regenerate with scripts/make_static_leaderboard.py)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_static_leaderboard_page_is_up_to_date() -> None:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_static_leaderboard.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
