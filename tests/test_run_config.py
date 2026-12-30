# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval --config: a config file gives the same run as the equivalent flags (issue #448)."""

from __future__ import annotations

import json

import pytest

from modo_sim import cli
from modo_sim.run_config import config_to_flags, expand_config, load_config


def _parser():
    """The modo-eval parser, captured without running anything."""
    captured = {}

    def fake_parse(self, argv=None, namespace=None):
        captured["p"] = self
        raise SystemExit(0)

    mp = pytest.MonkeyPatch()
    mp.setattr("argparse.ArgumentParser.parse_args", fake_parse)
    try:
        with pytest.raises(SystemExit):
            cli.main(["--world-model", "oracle"])
    finally:
        mp.undo()
    return captured["p"]


def test_yaml_and_json_load_the_same(tmp_path):
    (tmp_path / "a.yaml").write_text("world-model: oracle\ntrack: mixed\nseeds: 3\nbias: true\n")
    (tmp_path / "a.json").write_text(json.dumps({"world_model": "oracle", "track": "mixed", "seeds": 3, "bias": True}))
    p = _parser()
    assert config_to_flags(load_config(tmp_path / "a.yaml"), p) == config_to_flags(load_config(tmp_path / "a.json"), p)
    assert config_to_flags(load_config(tmp_path / "a.yaml"), p) == [
        "--world-model", "oracle", "--track", "mixed", "--seeds", "3", "--bias"]


def test_flags_on_the_command_line_override_the_file(tmp_path):
    cfg = tmp_path / "run.yaml"
    cfg.write_text("world-model: oracle\nseeds: 3\n")
    p = _parser()
    args = p.parse_args(expand_config(["--config", str(cfg), "--seeds", "5"], p))
    assert args.world_model == "oracle" and args.seeds == 5
    args = p.parse_args(expand_config([f"--config={cfg}"], p))
    assert args.seeds == 3


@pytest.mark.parametrize("bad, msg", [({"sedes": 3}, "unknown option"), ({"bias": "yes"}, "switch"),
                                      ({"seeds": [1, 2]}, "one value"), ({"track": {"a": 1}}, "unsupported"),
                                      ({"config": "x.yaml"}, "unknown option")])
def test_bad_entries_are_rejected(bad, msg):
    with pytest.raises(SystemExit, match=msg):
        config_to_flags(bad, _parser())


def test_wrong_value_is_caught_by_the_parser(tmp_path, capsys):
    cfg = tmp_path / "run.yaml"
    cfg.write_text("world-model: oracle\nprotocol: '9.9'\n")
    with pytest.raises(SystemExit):
        cli.main(["--config", str(cfg), "--dry-run"])
    assert "invalid choice" in capsys.readouterr().err


def test_config_and_flags_give_identical_result_files(tmp_path):
    out_f, out_c = tmp_path / "flags.json", tmp_path / "config.json"
    assert cli.main(["--world-model", "oracle", "--env-id", "ModoPickPlace-v1", "--seeds", "1",
                     "--out", str(out_f)]) == 0
    cfg = tmp_path / "run.yaml"
    cfg.write_text(f"world-model: oracle\nenv-id: ModoPickPlace-v1\nseeds: 1\nout: {out_c.as_posix()}\n")
    assert cli.main(["--config", str(cfg)]) == 0
    got_f, got_c = json.loads(out_f.read_text()), json.loads(out_c.read_text())
    for r in (got_f, got_c):   # wall-clock time is the only field that differs between two identical runs
        r["summary"].pop("seconds", None)
    assert got_f == got_c
