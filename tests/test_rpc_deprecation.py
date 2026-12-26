# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The RPC server stub left the package for examples/ (issue #147)."""
import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _fresh(name):
    sys.modules.pop("modo_sim.env.rpc_server", None)
    return name


def test_package_holds_no_server_code():
    text = (ROOT / "modo_sim" / "env" / "rpc_server.py").read_text()
    assert "ThreadingHTTPServer" not in text and "BaseHTTPRequestHandler" not in text
    assert (ROOT / "examples" / "rpc_server.py").exists()


def test_old_import_paths_warn_and_still_work_from_a_checkout():
    _fresh("x")
    with pytest.warns(DeprecationWarning, match="moved to examples/rpc_server.py"):
        from modo_sim.env import ModoRPCServer, RPCConfig  # noqa: F401
    assert RPCConfig().host == "127.0.0.1"
    _fresh("x")
    with pytest.warns(DeprecationWarning):
        mod = importlib.import_module("modo_sim.env.rpc_server")
    assert mod.ModoRPCServer is not None


def test_importing_modo_sim_env_does_not_warn(recwarn):
    importlib.reload(importlib.import_module("modo_sim.env"))
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning) and "rpc_server" in str(w.message)]
    import modo_sim.env as env
    assert "ModoRPCServer" not in env.__all__
    with pytest.raises(AttributeError):
        env.NoSuchThing  # noqa: B018


def test_installed_package_without_examples_gives_a_clear_error(monkeypatch, tmp_path):
    import modo_sim.env

    src = (ROOT / "modo_sim" / "env" / "rpc_server.py").read_text()
    fake = tmp_path / "a" / "b" / "rpc_server.py"
    fake.parent.mkdir(parents=True)
    fake.write_text(src)
    spec = importlib.util.spec_from_file_location("fake_rpc", fake)
    mod = importlib.util.module_from_spec(spec)
    with pytest.warns(DeprecationWarning), pytest.raises(ImportError, match="no examples/ folder"):
        spec.loader.exec_module(mod)
    assert modo_sim.env is not None
