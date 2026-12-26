# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The per-family leaderboard table is generated from the committed mixed-large result files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_family_table_is_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_family_table.py"), "--check"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
