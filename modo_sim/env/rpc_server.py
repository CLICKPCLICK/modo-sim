# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Deprecated: the RPC server stub moved to ``examples/rpc_server.py`` and is no longer installed (issue #147).

For one release, ``from modo_sim.env import ModoRPCServer, RPCConfig`` (and this module) still work from a
source checkout, with a ``DeprecationWarning``. In an installed package the example file is absent, so the
import fails with a message saying where the code went.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "rpc_server.py"
MESSAGE = ("modo_sim.env.rpc_server is deprecated: the RPC server stub has no authentication or input validation "
           "and moved to examples/rpc_server.py in the source repository; it will be removed from modo_sim in the "
           "next release")

warnings.warn(MESSAGE, DeprecationWarning, stacklevel=2)

if not EXAMPLE.exists():
    raise ImportError(MESSAGE + ". This installation has no examples/ folder; copy examples/rpc_server.py from "
                      "https://github.com/CLICKPCLICK/modo-sim if you need it.")

_spec = importlib.util.spec_from_file_location("modo_examples_rpc_server", EXAMPLE)
if _spec is None or _spec.loader is None:
    raise ImportError(MESSAGE + f". {EXAMPLE} cannot be loaded as a module.")
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod          # dataclasses look the module up while the file runs
_spec.loader.exec_module(_mod)
ModoRPCServer = _mod.ModoRPCServer
RPCConfig = _mod.RPCConfig

__all__ = ["ModoRPCServer", "RPCConfig"]
