# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Dev / locked test start states (modo_sim.bench.splits)."""

import pytest

from modo_sim.bench.splits import DEV_FIRST_SEED, TEST_FIRST_SEED, resolve_first_seed


def test_no_split_keeps_first_seed():
    assert resolve_first_seed(None, 123) == 123


def test_dev_split():
    assert resolve_first_seed("dev", 5) == DEV_FIRST_SEED == 200_000


def test_test_split_needs_a_reason(tmp_path):
    with pytest.raises(ValueError):
        resolve_first_seed("test", 0, log_path=tmp_path / "log.md")
    assert not (tmp_path / "log.md").exists()


def test_test_split_is_logged(tmp_path):
    log = tmp_path / "log.md"
    assert resolve_first_seed("test", 0, "paper table 2", label="run99", log_path=log) == TEST_FIRST_SEED
    resolve_first_seed("test", 0, "second | use", label="run100", log_path=log)
    text = log.read_text()
    assert text.count("| run") == 2 and "paper table 2" in text and "second / use" in text


def test_unknown_split():
    with pytest.raises(ValueError):
        resolve_first_seed("train", 0)
