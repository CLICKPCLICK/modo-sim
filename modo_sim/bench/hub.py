# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World models from the Hugging Face Hub: ``hf://owner/repo/path/to/wm.pt[@revision]`` (issue #158).

The file is downloaded with ``huggingface_hub.hf_hub_download`` (cached, so later runs reuse it) and then
loaded exactly like a local ``wm.pt``, through ``modo_sim.checkpoints.safe_load`` (``weights_only=True``).
Pin ``@revision`` (a commit hash) when results must stay the same.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

PREFIX = "hf://"


@dataclass(frozen=True)
class HubSpec:
    repo_id: str
    filename: str
    revision: str | None = None


def parse_hf_spec(spec: str) -> HubSpec:
    """``hf://owner/repo/path/to/file[@revision]`` -> repo id, file path in the repo and revision."""
    if not spec.startswith(PREFIX):
        raise ValueError(f"not an hf:// spec: {spec!r}")
    body, revision = spec[len(PREFIX):], None
    if "@" in body:
        body, revision = body.rsplit("@", 1)
        if not revision:
            raise ValueError(f"empty revision in {spec!r}")
    parts = body.split("/")
    if len(parts) < 3 or not all(parts):
        raise ValueError(f"expected hf://owner/repo/path/to/file[@revision], got {spec!r}")
    return HubSpec(f"{parts[0]}/{parts[1]}", "/".join(parts[2:]), revision)


def download(spec: str) -> Path:
    """Local path of the file named by an hf:// spec (downloaded once, then taken from the cache)."""
    s = parse_hf_spec(spec)
    from modo_sim.offline import fetch_file   # offline mode (issue #494): cache only, with a clear error

    try:
        return fetch_file(s.repo_id, s.filename, s.revision)
    except ImportError as e:
        raise ImportError('hf:// world models need huggingface_hub: pip install "modo-sim[train]"') from e


def provenance(spec: str) -> dict:
    """What ``summary`` records for an hf:// world model: repo, path, revision and the file's SHA-256."""
    s = parse_hf_spec(spec)
    path = download(spec)
    return {"world_model_hf_repo": s.repo_id, "world_model_hf_path": s.filename,
            "world_model_hf_revision": s.revision, "world_model_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


__all__ = ["HubSpec", "parse_hf_spec", "download", "provenance"]
