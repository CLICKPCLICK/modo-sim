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


def test_test_split_is_logged(tmp_path, monkeypatch):
    from modo_sim.bench import splits

    monkeypatch.setenv(splits.LOGGED_ENV, "none")   # so teardown removes what resolve_first_seed sets
    monkeypatch.setattr(splits, "_LOGGED_TEST_USES", set())
    log = tmp_path / "log.md"
    assert resolve_first_seed("test", 0, "paper table 2", label="run99", log_path=log) == TEST_FIRST_SEED
    resolve_first_seed("test", 0, "second | use", label="run100", log_path=log)
    text = log.read_text()
    assert text.count("| run") == 2 and "paper table 2" in text and "second / use" in text


def test_unknown_split():
    with pytest.raises(ValueError):
        resolve_first_seed("train", 0)


def test_test_range_is_refused_without_a_logged_split(monkeypatch):
    from modo_sim.bench import splits

    monkeypatch.delenv(splits.UNLOCK_ENV, raising=False)
    monkeypatch.delenv(splits.LOGGED_ENV, raising=False)
    monkeypatch.setattr(splits, "_LOGGED_TEST_USES", set())
    with pytest.raises(ValueError, match="locked test range"):
        resolve_first_seed(None, 900_000)
    with pytest.raises(ValueError, match="locked test range"):
        resolve_first_seed(None, 899_995, n_seeds=10)          # a range that runs into the test states
    with pytest.raises(ValueError, match="locked test range"):
        splits.check_seed_range(900_000, 80, split="test")    # "test" without the logged use
    assert resolve_first_seed(None, 200_000, n_seeds=80) == 200_000
    assert splits.check_seed_range(200_000, 80) == "dev"
    assert splits.check_seed_range(0, 30) == "custom"


def test_logged_test_use_opens_the_range(tmp_path, monkeypatch):
    from modo_sim.bench import splits

    monkeypatch.delenv(splits.UNLOCK_ENV, raising=False)
    monkeypatch.setattr(splits, "_LOGGED_TEST_USES", set())
    monkeypatch.setenv(splits.LOGGED_ENV, "none")   # so teardown removes what resolve_first_seed sets
    first = resolve_first_seed("test", 0, "paper table", label="r", log_path=tmp_path / "log.md", n_seeds=80)
    assert splits.check_seed_range(first, 80, split="test") == "test"
    with pytest.raises(ValueError):            # without split="test" the range stays closed
        splits.check_seed_range(first, 80)


def test_unlock_env_is_labelled_not_official(monkeypatch):
    from modo_sim.bench import splits

    monkeypatch.setattr(splits, "_LOGGED_TEST_USES", set())
    monkeypatch.delenv(splits.LOGGED_ENV, raising=False)
    monkeypatch.setenv(splits.UNLOCK_ENV, "1")
    assert splits.check_seed_range(900_000, 5) == "unlocked-test"


def test_overlap_check_covers_the_whole_ranges():
    from modo_sim.bench.splits import seed_overlaps

    ov = seed_overlaps([201_499, 201_500, 201_501, 950_000, 999_999, 1_000_000, 600_000])
    assert ov == {"dev": [(201_499, 201_501)], "test": [(950_000, 950_000), (999_999, 999_999)]}
