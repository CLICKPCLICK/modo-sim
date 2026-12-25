# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The leaderboard Space shows the same tables as benchmarks/LEADERBOARD.md and links files that exist."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spaces" / "leaderboard"))

from leaderboard_data import BLOB, Leaderboard  # noqa: E402


def test_space_tables_match_the_markdown_leaderboard() -> None:
    lb = Leaderboard(ROOT)
    page = (ROOT / "benchmarks" / "LEADERBOARD.md").read_text(encoding="utf-8")
    blocks = dict(re.findall(r"<!-- leaderboard:([\w-]+) -->\n(.*?)<!-- /leaderboard -->", page, re.S))
    assert set(lb.tracks()) == set(blocks)
    for track in lb.tracks():
        assert lb.markdown(track) == blocks[track], track
        assert any("oracle" in label.lower() for label in lb.row_labels(track)), track


def test_rows_have_scores_and_links_to_existing_files() -> None:
    lb = Leaderboard(ROOT)
    for track in lb.tracks():
        for i, _ in enumerate(lb.row_labels(track)):
            scores = lb.scores(track, i)
            assert scores and all(0.0 <= s["physics"] <= 1.0 for s in scores)
            for target in re.findall(r"\]\(([^)]+)\)", lb.links(track, i)):
                assert target.startswith(BLOB)
                assert (ROOT / target[len(BLOB) + 1:]).exists(), target
