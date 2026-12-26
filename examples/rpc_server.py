# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Example: an experimental RPC server stub for remote Modo rollouts. Not for use on a network.

The server shares one environment between all requests and has no authentication, request-size limits or
input validation, so concurrent clients can interfere with each other. It binds to 127.0.0.1 by default;
do not change ``RPCConfig.host`` to a public address.

This file used to ship inside the package as ``modo_sim.env.rpc_server`` (issue #147). An unauthenticated
server does not belong in a library, so it now lives in ``examples/`` and is not installed. Use it from a
source checkout::

    import sys; sys.path.insert(0, "examples")
    from rpc_server import ModoRPCServer, RPCConfig
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import numpy as np


def _to_json_safe(value: Any) -> Any:
    """Recursively convert numpy arrays and scalars into JSON-serializable types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    return value


@dataclass
class RPCConfig:
    """Network endpoint configuration for remote Modo environment serving."""

    host: str = "127.0.0.1"
    port: int = 8765


class ModoRPCServer:
    """Minimal JSON-over-HTTP RPC server stub wrapping a Gymnasium ``ModoEnv``."""

    def __init__(self, env_factory: Callable[[], Any], config: RPCConfig | None = None) -> None:
        self.env_factory = env_factory
        self.config = config or RPCConfig()
        self._env: Any | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _get_env(self) -> Any:
        if self._env is None:
            self._env = self.env_factory()
        return self._env

    def handle_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Dispatch an in-process or wire JSON RPC command."""
        method = payload.get("method")
        params = payload.get("params", {}) or {}

        if method == "ping":
            return {"ok": True, "status": "ready"}
        if method == "reset":
            env = self._get_env()
            obs, info = env.reset(seed=params.get("seed"))
            return {"ok": True, "obs": _to_json_safe(obs), "info": _to_json_safe(info)}
        if method == "step":
            env = self._get_env()
            action = np.asarray(params["action"], dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            return {
                "ok": True,
                "obs": _to_json_safe(obs),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "info": _to_json_safe(info),
            }
        if method == "get_object_poses":
            env = self._get_env()
            return {"ok": True, "poses": _to_json_safe(env.unwrapped.get_object_poses())}
        if method == "close":
            if self._env is not None:
                self._env.close()
                self._env = None
            return {"ok": True}

        return {"ok": False, "error": f"Unknown RPC method: {method!r}"}

    def start(self, background: bool = True) -> None:
        """Start the lightweight HTTP JSON server."""
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8")) if raw else {}
                resp = server_ref.handle_request(req)
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer((self.config.host, self.config.port), _Handler)
        if background:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
        else:
            self._httpd.serve_forever()

    def stop(self) -> None:
        """Shut down the HTTP server and underlying environment."""
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._env is not None:
            self._env.close()
            self._env = None


__all__ = ["ModoRPCServer", "RPCConfig"]
