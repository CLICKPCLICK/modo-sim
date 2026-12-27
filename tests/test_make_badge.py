# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""scripts/make_badge.py (issue #256): a valid, deterministic SVG badge from a result file."""

from __future__ import annotations

import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_badge", ROOT / "scripts" / "make_badge.py")
mb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mb)

RESULT = {"summary": {"spearman": 0.93, "core": {"spearman": 0.81,
                                                  "physics_episode_equivalent": {"pee": 12, "pee_lower_bound": None}}}}


def _write(tmp_path, d, name="r.json"):
    f = tmp_path / name
    f.write_text(json.dumps(d))
    return f


def test_pee_badge_is_valid_svg_and_deterministic(tmp_path):
    f = _write(tmp_path, RESULT)
    a, b = tmp_path / "a.svg", tmp_path / "b.svg"
    assert mb.main([str(f), "--out", str(a)]) == 0 and mb.main([str(f), "--out", str(b)]) == 0
    assert a.read_bytes() == b.read_bytes()
    root = ET.fromstring(a.read_text())
    assert root.tag.endswith("svg") and root.attrib["aria-label"] == "Modo: worth 12 physics episodes"


def test_lower_bound_and_spearman_variants():
    lb = {"summary": {"core": {"physics_episode_equivalent": {"pee": None, "pee_lower_bound": 30}}}}
    assert mb.badge_text(lb)[0] == "worth > 30 physics episodes"
    assert mb.badge_text(RESULT, "spearman") == ("Spearman core 0.81", mb.COLOR_MID)
    assert mb.badge_text(RESULT, "spearman", all_policies=True) == ("Spearman 0.93", mb.COLOR_GOOD)


def test_clear_error_when_the_field_is_missing(tmp_path, capsys):
    old = _write(tmp_path, {"summary": {"spearman": 0.9, "core": {}}}, "old.json")
    assert mb.main([str(old)]) == 1
    assert "has no summary.core.physics_episode_equivalent" in capsys.readouterr().out
    with pytest.raises(KeyError, match="core.spearman"):
        mb.badge_text({"summary": {"core": {"spearman": float("nan")}}}, "spearman")
    assert mb.main([str(_write(tmp_path, [1, 2], "x.json"))]) == 1


def test_special_characters_are_escaped():
    root = ET.fromstring(mb.svg("A&B <x>", "worth 3 physics episodes", mb.COLOR_INFO))
    assert root.attrib["aria-label"] == "A&B <x>: worth 3 physics episodes"
