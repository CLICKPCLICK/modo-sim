# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Transactional per-work-unit checkpoints for long benchmark runs.

The partial SQLite file is private to one output and can be written by worker
processes. Committed records survive interruption; a failed transaction cannot
leave a half-written record. Output is replaced before the checkpoint is removed.
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import io
import json
import os
import math
from pathlib import Path
import sqlite3
import sys
import stat
import time
import uuid

import numpy as np


def file_identity(path):
    """Include the content, not just the name, of any local input checkpoint."""
    if path is None or not Path(path).is_file():
        return str(path)
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return [str(path), h.hexdigest()]


def command() -> str:
    """Record the scientific invocation without the operational stop/resume flags."""
    args = iter(sys.argv)
    kept = []
    for arg in args:
        if arg == "--resume" or arg.startswith("--max-minutes="):
            continue
        if arg == "--max-minutes":
            next(args, None)
            continue
        kept.append(arg)
    return " ".join(kept)


def code_identity():
    """Fingerprint checked-out/installed benchmark code, including uncommitted edits."""
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for folder in ("modo_sim", "benchmarks"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and path.suffix in (".py", ".xml", ".json"):
                # Also includes the packaged velocity estimator and scene assets.
                digest.update(str(path.relative_to(root)).encode())
                digest.update(b"\0")
                digest.update(bytes.fromhex(file_identity(path)[1]))
    return digest.hexdigest()


def max_minutes(value):
    minutes = float(value)
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("--max-minutes must be finite and positive")
    return minutes


def add_resume_options(parser):
    parser.add_argument("--resume", action="store_true",
                        help="Reuse completed work in <out>.partial.sqlite3; without --resume a run refuses "
                             "to overwrite an existing partial file.")
    parser.add_argument("--max-minutes", type=max_minutes, default=None,
                        help="Stop after the current work unit when this many minutes elapse, keep "
                             "<out>.partial.sqlite3 and exit 3; rerun with --resume.")


class StoppedEarly(Exception):
    """The run reached its budget after persisting a complete work unit."""


def expired(deadline):
    return deadline is not None and time.monotonic() >= deadline


def bounded_jobs(executor, function, arguments, workers, deadline):
    """Keep at most one outstanding job per worker; drain running jobs on a timed stop."""
    from concurrent.futures import FIRST_COMPLETED, wait

    todo = iter(arguments)
    pending = set()
    stopped = False

    def submit():
        try:
            args = next(todo)
        except StopIteration:
            return False
        pending.add(executor.submit(function, *args))
        return True

    for _ in range(workers):
        if not submit():
            break
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            try:
                yield future.result()
            except StoppedEarly:
                stopped = True
        if expired(deadline):
            stopped = True
        if not stopped:
            for _ in done:
                if not submit():
                    break
    if stopped:
        raise StoppedEarly


def atomic_write(path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unlike NamedTemporaryFile, an exclusive open applies the process umask
    # to 0666 exactly as an ordinary write does, without changing global umask.
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class Checkpoint:
    """One SQLite record per completed unit, with a versioned run signature."""

    def __init__(self, path, deadline=None):
        self.path = Path(path)
        self.deadline = deadline

    @classmethod
    def start(cls, out, settings, resume=False, deadline=None):
        cp = cls(str(out) + ".partial.sqlite3", deadline)
        cp.path.parent.mkdir(parents=True, exist_ok=True)
        if cp.path.exists() and not resume:
            raise ValueError(f"Partial run exists at {cp.path}; use --resume or remove it to start over")
        signature = json.dumps({"format": 2, "settings": settings}, sort_keys=True, default=str)
        with closing(cp.connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (signature TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
            stored = db.execute("SELECT signature FROM metadata").fetchone()
            if stored is None:
                db.execute("INSERT INTO metadata VALUES (?)", (signature,))
            elif stored[0] != signature:
                raise ValueError(f"Resume settings do not match {cp.path}; use the original inputs or a new --out")
        return cp

    def connect(self):
        return sqlite3.connect(self.path, timeout=60)

    def get(self, key):
        with closing(self.connect()) as db:
            row = db.execute("SELECT value FROM records WHERE key = ?", (key,)).fetchone()
        return None if row is None else row[0]

    def put(self, key, value):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO records VALUES (?, ?)", (key, value))
        if expired(self.deadline):
            raise StoppedEarly

    def get_json(self, key):
        value = self.get(key)
        return None if value is None else json.loads(value)

    def put_json(self, key, value):
        self.put(key, json.dumps(value).encode())

    def get_arrays(self, key):
        value = self.get(key)
        if value is None:
            return None
        with np.load(io.BytesIO(value), allow_pickle=False) as arrays:
            return tuple(arrays[f"arr_{i}"] for i in range(len(arrays.files)))

    def put_arrays(self, key, *arrays):
        buffer = io.BytesIO()
        np.savez_compressed(buffer, *arrays)
        self.put(key, buffer.getvalue())

    def count(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT COUNT(*) FROM records").fetchone()[0]

    def stop(self, minutes):
        print(f"stopped after {minutes:g} min: {self.count()} completed checkpoint records; rerun with --resume",
              flush=True)
        raise SystemExit(3)

    def finish(self, out, result, indent=1, newline=False):
        suffix = "\n" if newline else ""
        atomic_write(out, (json.dumps(result, indent=indent) + suffix).encode())
        self.path.unlink()
