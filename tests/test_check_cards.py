# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Hugging Face cards match the repository (issue #451): the cards pass, deliberately wrong cards fail."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_cards", ROOT / "scripts" / "check_cards.py")
assert _spec is not None and _spec.loader is not None
ck = importlib.util.module_from_spec(_spec)
sys.modules["check_cards"] = ck
_spec.loader.exec_module(ck)


@pytest.fixture
def cards(tmp_path):
    shutil.copytree(ROOT / "cards", tmp_path / "cards")
    return tmp_path / "cards"


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, old
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def test_repository_cards_pass(capsys):
    assert ck.check() == []
    assert ck.main([]) == 0 and "0 card problem(s)" in capsys.readouterr().out


def test_generated_table_matches_the_result_files():
    table = ck.render("kit-reference")
    assert "| Physics oracle (upper reference) | 0.80 | 0.023 | 0.025 |" in table
    assert "| Frozen world (lower reference) | undefined | 0.180 | 0.577 |" in table
    card = (ROOT / "cards" / "modo-fidelity-kit.md").read_text(encoding="utf-8")
    assert table in card


def test_a_wrong_number_is_found_and_rewritten(cards, monkeypatch):
    card = cards / "modo-fidelity-kit.md"
    _edit(card, "| Physics oracle (upper reference) | 0.80 |", "| Physics oracle (upper reference) | 0.99 |")
    assert any("table kit-reference differs from the result files" in p for p in ck.check(cards))
    assert ck.write(cards) == ["modo-fidelity-kit.md"]
    assert ck.check(cards) == []


def test_numbers_outside_markers_wrong_licence_and_pinned_version(cards):
    card = cards / "modo-pushl.md"
    _edit(card, "license: apache-2.0", "license: cc-by-nc-4.0")
    card.write_text(card.read_text(encoding="utf-8") + "\n| Model | Spearman |\n| --- | --- |\n| x | 0.9 |\n"
                    "\npip install modo-sim==0.0.1\n", encoding="utf-8")
    problems = "\n".join(ck.check(cards))
    assert "cards/modo-pushl.md: license cc-by-nc-4.0 differs" in problems
    assert "cards/modo-pushl.md: a table of benchmark numbers outside card-table markers" in problems
    assert "cards/modo-pushl.md: pins modo-sim==0.0.1" in problems


def test_missing_markers_and_unknown_table(cards):
    card = cards / "modo-fidelity-kit.md"
    text = card.read_text(encoding="utf-8")
    card.write_text(text.replace("<!-- card-table:kit-reference -->", "<!-- card-table:nope -->"), encoding="utf-8")
    problems = "\n".join(ck.check(cards))
    assert "the generated table kit-reference is missing" in problems
    assert "card-table:nope is not defined" in problems


def test_row_files_are_registered_and_have_the_stated_start_states(monkeypatch):
    cfg = {**ck.CARD_TABLES["kit-reference"], "seeds": 80}
    monkeypatch.setitem(ck.CARD_TABLES, "kit-reference", cfg)
    assert any("has 50 start states, the table states 80" in p for p in ck.check())
    bad = {**cfg, "seeds": 50, "rows": [{"label": "x", "files": ["push_t/not_a_file.json"]}]}
    monkeypatch.setitem(ck.CARD_TABLES, "kit-reference", bad)
    with pytest.raises(FileNotFoundError):
        ck.check()
