# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Run options from a config file: ``modo-eval --config run.yaml`` (issue #448).

A config file holds the same options as the command line, one key per option. Keys are the option names without
the leading dashes; ``world-model`` and ``world_model`` both work. YAML needs PyYAML (``pip install pyyaml``);
JSON needs nothing extra::

    # run.yaml
    world-model: oracle
    track: mixed
    seeds: 30
    workers: 4
    bias: true
    out: oracle_mixed.json

The file is turned into the equivalent flags, placed before the flags typed on the command line, so a flag on the
command line overrides the file's value for that option. A switch set to ``true`` in the file (``bias: true``)
cannot be turned off again from the command line; leave it out of the file instead. Unknown keys and values of
the wrong shape are errors. Because the file becomes flags, the result's ``summary.command`` records the resolved
options, and ``modo-eval reproduce`` reruns a config run like any other.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

__all__ = ["load_config", "config_to_flags", "expand_config"]


def load_config(path: Path) -> dict[str, Any]:
    """Read a YAML or JSON config file into a dict of option name to value."""
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as e:  # pragma: no cover - depends on the installation
            raise SystemExit(f"modo-eval --config {path}: reading YAML needs PyYAML (pip install pyyaml); "
                             "or write the config as JSON") from e
        data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SystemExit(f"modo-eval --config {path}: the file must hold a mapping of option names to values")
    return data


def _actions(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    """Long option name without dashes -> action, for every option the parser accepts."""
    out = {}
    for a in parser._actions:
        for s in a.option_strings:
            if s.startswith("--"):
                out[s[2:]] = a
    return out


def config_to_flags(cfg: dict[str, Any], parser: argparse.ArgumentParser, source: str = "config") -> list[str]:
    """The command-line flags equivalent to ``cfg``; raise ``SystemExit`` with a clear message on a bad entry."""
    acts = _actions(parser)
    flags: list[str] = []
    for key, value in cfg.items():
        name = str(key).replace("_", "-")
        act = acts.get(name)
        if act is None or name in ("config", "help", "version"):
            known = ", ".join(sorted(k for k in acts if k not in ("config", "help", "version")))
            raise SystemExit(f"modo-eval {source}: unknown option {key!r}; options are: {known}")
        opt = f"--{name}"
        if isinstance(act, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            if not isinstance(value, bool):
                raise SystemExit(f"modo-eval {source}: {key!r} is a switch; give true or false")
            if value == isinstance(act, argparse._StoreTrueAction):
                flags.append(opt)
            continue
        many = act.nargs in ("+", "*") or isinstance(act.nargs, int)
        if isinstance(value, (list, tuple)):
            if not many:
                raise SystemExit(f"modo-eval {source}: {key!r} takes one value, not a list")
            if act.nargs == "+" and not value:
                raise SystemExit(f"modo-eval {source}: {key!r} needs at least one value")
            flags += [opt, *(str(v) for v in value)]
        elif isinstance(value, (dict, bool)) or value is None:
            raise SystemExit(f"modo-eval {source}: {key!r} has an unsupported value {value!r}")
        else:
            flags += [opt, str(value)]
    return flags


def expand_config(argv: list[str], parser: argparse.ArgumentParser) -> list[str]:
    """Replace ``--config FILE`` in ``argv`` by the file's flags, placed first so typed flags win."""
    idx = [i for i, a in enumerate(argv) if a == "--config" or a.startswith("--config=")]
    if not idx:
        return argv
    if len(idx) > 1:
        raise SystemExit("modo-eval: give --config once")
    i = idx[0]
    if argv[i] == "--config":
        if i + 1 >= len(argv):
            raise SystemExit("modo-eval: --config needs a file")
        path, rest = argv[i + 1], argv[:i] + argv[i + 2:]
    else:
        path, rest = argv[i].split("=", 1)[1], argv[:i] + argv[i + 1:]
    return config_to_flags(load_config(Path(path)), parser, f"--config {path}") + rest
