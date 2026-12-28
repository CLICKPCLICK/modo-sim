# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Offline mode: run without internet once the assets are cached (issue #494). See "Offline runs" in
docs/getting-started.md.

``MODO_OFFLINE=1`` (or Hugging Face's own ``HF_HUB_OFFLINE=1``) forbids every download modo-sim makes. Files then
come only from the local Hugging Face cache (or ``--kit-dir``), and a file that is not there raises
:class:`MissingAssetError`, which names the repository, the files and the command that fetches them. Everything
modo-sim downloads goes through :func:`fetch_file` and :func:`fetch_files`: the Fidelity Kit (``modo-eval``),
``hf://`` world models and files that ``modo-eval reproduce`` needs. ``modo-eval prefetch`` fills the cache while
online.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path

__all__ = ["OFFLINE_VARIABLES", "MissingAssetError", "fetch_file", "fetch_files", "is_offline"]

OFFLINE_VARIABLES = ("MODO_OFFLINE", "HF_HUB_OFFLINE")
TRAIN_EXTRA = 'downloading from the Hugging Face Hub needs huggingface_hub: pip install "modo-sim[train]"'


def is_offline() -> bool:
    """Whether downloads are forbidden: ``MODO_OFFLINE`` or ``HF_HUB_OFFLINE`` set to 1, true, yes or on."""
    return any(os.environ.get(v, "").strip().lower() in ("1", "true", "yes", "on") for v in OFFLINE_VARIABLES)


class MissingAssetError(FileNotFoundError):
    """A file modo-sim needs is not cached and downloads are forbidden (offline mode) or failed."""

    def __init__(self, repo_id: str, files: Sequence[str], revision: str | None = None, hint: str = "",
                 offline: bool = True):
        self.repo_id, self.files, self.revision = repo_id, list(files), revision
        at = f"@{revision}" if revision else ""
        if not offline:
            super().__init__(f"{len(self.files)} file(s) are not in {repo_id}{at} after the download: "
                             f"{', '.join(self.files)}. Check the repository and the revision.")
            return
        rev = f" --revision {revision}" if revision else ""
        how = hint or (f"run `modo-eval prefetch` (or `hf download {repo_id}{rev} {' '.join(self.files)}`) once "
                       "while online")
        super().__init__(f"offline mode: {len(self.files)} file(s) of {repo_id}{at} are not in the local cache: "
                         f"{', '.join(self.files)}. To prepare the cache, {how}; or unset MODO_OFFLINE and "
                         "HF_HUB_OFFLINE to allow the download.")


def _options(cache_dir: str | Path | None) -> dict:
    """Extra download arguments, only when needed: an online call stays exactly what it was before offline mode."""
    out: dict = {}
    if is_offline():
        out["local_files_only"] = True
    if cache_dir:
        out["cache_dir"] = str(cache_dir)
    return out


def fetch_file(repo_id: str, filename: str, revision: str | None = None, cache_dir: str | Path | None = None) -> Path:
    """One file of a Hugging Face repository: downloaded once, then from the cache; cache only in offline mode."""
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
    except ImportError as e:
        raise ImportError(TRAIN_EXTRA) from e
    try:
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision,
                                    **_options(cache_dir=cache_dir)))
    except (LocalEntryNotFoundError, OfflineModeIsEnabled) as e:
        if is_offline():
            raise MissingAssetError(repo_id, [filename], revision) from e
        raise


def fetch_files(repo_id: str, files: Sequence[str], revision: str | None = None, local_dir: str | Path | None = None,
                cache_dir: str | Path | None = None) -> Path:
    """Several files of a repository in one folder (a cache snapshot, or ``local_dir``); returns the folder.

    In offline mode the files must already be there (in ``local_dir`` if given, else in the cache); every requested
    file is checked, and the missing ones are named in the :class:`MissingAssetError`.
    """
    if is_offline() and local_dir is not None:
        missing = [f for f in files if not (Path(local_dir) / f).is_file()]
        if missing:
            raise MissingAssetError(repo_id, missing, revision,
                                    hint=f"copy them into {local_dir} or run `modo-eval prefetch --kit-dir {local_dir}` "
                                         "once while online")
        return Path(local_dir)
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
    except ImportError as e:
        raise ImportError(TRAIN_EXTRA) from e
    try:
        folder = Path(snapshot_download(repo_id, allow_patterns=list(files), revision=revision,
                                        local_dir=str(local_dir) if local_dir else None,
                                        **_options(cache_dir=cache_dir)))
    except (LocalEntryNotFoundError, OfflineModeIsEnabled) as e:
        if is_offline():
            raise MissingAssetError(repo_id, files, revision) from e
        raise
    missing = [f for f in files if not (folder / f).is_file()]   # a cached snapshot can hold only some of them
    if missing:
        raise MissingAssetError(repo_id, missing, revision, offline=is_offline())
    return folder
