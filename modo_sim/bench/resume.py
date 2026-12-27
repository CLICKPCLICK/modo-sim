# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Stop and resume for long scripts: one place to import from (issue #480).

Two stores, same rules: a finished work unit is written atomically, a stored run signature refuses a resume with
other settings, and the final output is written atomically before any partial state is removed.

* :class:`Checkpoint` (from :mod:`modo_sim.bench.checkpoint`): one SQLite file ``<out>.partial.sqlite3``. Safe for
  worker processes; used by ``modo_sim.bench.fidelity``, ``benchmarks/chaos_map.py`` and
  ``benchmarks/fqe_baseline.py``.
* :class:`PartStore`: a folder of JSON part files plus a manifest. Each finished unit is a readable file that can be
  copied out of a stopped session (a Kaggle output, a Drive folder) and attached to the next one. Used by
  ``benchmarks/exploitability.py`` and, through it, ``benchmarks/exploitation_curve.py``.

Both stop on a time budget (``--max-minutes``) after a unit is saved by raising :class:`StoppedEarly`. Script
authors: see ``docs/long-runs.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
from pathlib import Path
import re
from typing import Any

from modo_sim.bench.checkpoint import (
    Checkpoint,
    StoppedEarly,
    add_resume_options,
    atomic_write,
    bounded_jobs,
    code_identity,
    command,
    expired,
    file_identity,
    max_minutes,
)

__all__ = [
    "Checkpoint", "PartStore", "StoppedEarly", "add_resume_options", "atomic_write", "bounded_jobs",
    "code_identity", "command", "deadline_from", "expired", "file_identity", "max_minutes", "write_json",
]

MANIFEST = ".manifest"
FORMAT = 1
_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def write_json(path: str | Path, obj: Any, indent: int | None = 1, newline: bool = False) -> Path:
    """Write ``json.dumps(obj, indent=indent)`` (plus ``"\\n"`` if ``newline``) atomically; returns the path.

    On Linux and macOS the bytes are those of ``Path.write_text(json.dumps(obj, indent=indent))``, so a script can
    switch to this without changing its output (on Windows, line ends stay ``\n`` instead of becoming ``\r\n``).
    A stop during the write leaves the old file or none, never half a file.
    """
    atomic_write(path, (json.dumps(obj, indent=indent) + ("\n" if newline else "")).encode("utf-8"))
    return Path(path)


def deadline_from(minutes: float | None) -> float | None:
    """A ``time.monotonic()`` deadline ``minutes`` from now (None for no limit), for ``--max-minutes``."""
    import time

    return None if minutes is None else time.monotonic() + 60.0 * float(minutes)


def _signature(settings: Any) -> dict:
    return {"format": FORMAT, "settings": json.loads(json.dumps(settings, sort_keys=True, default=str))}


class PartStore:
    """A folder of finished work units: ``<directory>/<key>.json`` and a manifest with the run signature.

    ``settings`` is everything that changes a unit's result (inputs and their hashes, code version, parameters);
    opening a folder whose manifest holds other settings raises ``ValueError`` instead of mixing results. A folder
    with part files but no manifest (written before this helper existed) is adopted when ``adopt_legacy`` is true:
    its manifest is written with the given settings.
    """

    def __init__(self, directory: str | Path, settings: Any, deadline: float | None = None,
                 adopt_legacy: bool = True, log: Callable[[str], None] | None = None) -> None:
        self.directory = Path(directory)
        self.deadline = deadline
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest = self.directory / MANIFEST
        signature = _signature(settings)
        if manifest.exists():
            stored = json.loads(manifest.read_text(encoding="utf-8"))
            if stored != signature:
                changed = sorted(k for k in set(stored.get("settings", {})) | set(signature["settings"])
                                 if stored.get("settings", {}).get(k) != signature["settings"].get(k))
                raise ValueError(f"{self.directory} holds parts made with other settings ({', '.join(changed)}); "
                                 "use the original settings or a new output folder")
        else:
            legacy = self.keys()
            if legacy and not adopt_legacy:
                raise ValueError(f"{self.directory} holds parts without a manifest; remove them or adopt them")
            if legacy and log is not None:
                log(f"adopting {len(legacy)} saved parts in {self.directory} (no manifest yet)")
            atomic_write(manifest, json.dumps(signature, indent=1, sort_keys=True).encode("utf-8"))

    def path(self, key: str) -> Path:
        if not _KEY.match(key):
            raise ValueError(f"part key {key!r}: use letters, digits, '.', '_' and '-' only")
        return self.directory / f"{key}.json"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def get(self, key: str) -> Any:
        """The saved unit, or None if it is not done yet."""
        p = self.path(key)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def put(self, key: str, value: Any) -> None:
        """Save a finished unit atomically; then raise :class:`StoppedEarly` if the deadline has passed."""
        atomic_write(self.path(key), json.dumps(value).encode("utf-8"))
        if expired(self.deadline):
            raise StoppedEarly

    def get_or_run(self, key: str, run: Callable[[], Any]) -> Any:
        """The saved unit, or ``run()`` saved under ``key`` (stopping afterwards if the deadline has passed)."""
        saved = self.get(key)
        if saved is not None:
            return saved
        value = run()
        self.put(key, value)
        return value

    def keys(self) -> list[str]:
        return sorted(p.stem for p in self.directory.glob("*.json") if _KEY.match(p.stem))

    def merge(self, keys: Iterable[str]) -> list[Any]:
        """The saved units in the given order; raises ``KeyError`` naming every unit that is not done."""
        keys = list(keys)
        missing = [k for k in keys if not self.has(k)]
        if missing:
            raise KeyError(f"{len(missing)} parts not done in {self.directory}: {', '.join(missing[:5])}"
                           + (" ..." if len(missing) > 5 else ""))
        return [self.get(k) for k in keys]

    def remove(self) -> None:
        """Delete the part files and the manifest (call only after the merged output is written)."""
        for k in self.keys():
            self.path(k).unlink(missing_ok=True)
        (self.directory / MANIFEST).unlink(missing_ok=True)
        try:
            self.directory.rmdir()
        except OSError:
            pass
