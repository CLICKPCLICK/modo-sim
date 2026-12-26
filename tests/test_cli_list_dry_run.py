# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval list and --dry-run (issue #161)."""
import pytest

from modo_sim import cli


def test_list_shows_tasks_tracks_and_model_forms(capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    for env_id in cli.ENV_IDS:
        assert env_id in out
    assert "mixed        10 policies x 30 start states" in out
    assert "mixed-large  20 policies" in out and "heldout      13 policies" in out
    assert "package.module:Class" in out and "oracle" in out


def test_track_policy_names_match_the_track_sizes():
    assert cli.track_policies(cli.TRACKS["quick"]) == ["dp_pusht_state_step10000", "dp_pusht_state_step50000",
                                                       "dp_pusht_state_step100000", "random", "hold"]
    assert len(cli.track_policies(cli.TRACKS["mixed"])) == 10


@pytest.fixture
def no_runs(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a dry run must not download or run the benchmark")
    import modo_sim.bench.fidelity as fidelity

    monkeypatch.setattr(cli, "download_kit", boom)
    monkeypatch.setattr(fidelity, "run_benchmark", boom)
    monkeypatch.setattr("modo_sim.bench.protocol.run_imagined", boom)
    monkeypatch.setattr("modo_sim.bench.protocol.run_imagined_batch", boom)


def test_dry_run_runs_no_rollouts(no_runs, capsys, tmp_path):
    rc = cli.main(["--world-model", "oracle", "--track", "mixed", "--seeds", "3", "--dry-run",
                   "--out", str(tmp_path / "x.json")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Dry run: 10 policies x 3 start states (200000 to 200002), 150 steps" in out
    assert "expert_eps0.25" in out and "not downloaded in a dry run" in out
    assert "Time estimate: about" in out
    assert not (tmp_path / "x.json").exists()


def test_dry_run_with_the_kit_model_or_skip_check(no_runs, capsys):
    assert cli.main(["--world-model", "kit", "--track", "quick", "--dry-run"]) == 0
    assert "the kit model is not downloaded" in capsys.readouterr().out
    assert cli.main(["--world-model", "oracle", "--env-id", "ModoPushL-v0", "--track", "quick", "--dry-run",
                     "--skip-check"]) == 0
    out = capsys.readouterr().out
    assert "4 policies x 5 start states" in out and "skipped (--skip-check" in out


def test_help_mentions_dry_run(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "--dry-run" in capsys.readouterr().out
