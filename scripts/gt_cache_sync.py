# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Share a ground-truth cache (``--gt-cache``) through a Hugging Face dataset repository.

Physics rollouts do not depend on the world model, so every scoring run of a track computes the same ones. A run
can start from a cache someone already filled:

    python scripts/gt_cache_sync.py download --repo clickpclick/modo-gt-cache --out .modo_gt_cache
    modo-eval --world-model ... --track mixed --gt-cache .modo_gt_cache

and the owner publishes a finished cache (with a write token in the environment, ``HF_TOKEN``; nothing is stored):

    python scripts/gt_cache_sync.py upload .modo_gt_cache --repo clickpclick/modo-gt-cache

Safety:

* ``upload`` writes ``manifest.json`` next to the files: the SHA-256 and size of every cache entry and the modo-sim
  and MuJoCo versions that made them. Only complete entries are listed (``*.npz``, never ``*.tmp``).
* ``download`` fetches into a temporary folder first. An entry is moved into the cache only if its SHA-256 and size
  match the manifest, it opens as an ``.npz`` with the expected arrays, and its name carries a cache key. Anything
  else, including a partial download, is never used. Entries are moved with an atomic rename and existing ones are
  never overwritten.
* The benchmark still checks keys: an entry's file name holds the hash of the policy, scene, modo-sim and MuJoCo
  versions (``modo_sim.bench.protocol._ground_truth_key``), so an entry from another version is simply not found
  and the rollout is recomputed. ``download`` says how many entries were made with the versions installed here.

``--repo`` may also be a local folder (for tests and for copying a cache between machines without the Hub).
Downloading needs no token. Nothing is uploaded unless ``upload`` is run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

MANIFEST = "manifest.json"
ARRAYS = {"states", "frames", "pos_actions", "deltas", "covs"}
ENTRY = re.compile(r"^.+__s\d+_h\d+_(matched|v0)_[0-9a-f]{12}\.npz$")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict:
    """The modo-sim and MuJoCo versions installed here (they are part of every cache key)."""
    import mujoco

    from modo_sim import __version__

    return {"modo_version": __version__, "mujoco_version": mujoco.__version__}


def entries(cache: Path) -> list[Path]:
    """Complete cache entries in ``cache`` (``*.npz`` with a cache-key name; temporary files are skipped)."""
    return sorted(p for p in cache.glob("*.npz") if ENTRY.match(p.name))


def write_manifest(cache: Path) -> dict:
    """Write ``manifest.json`` for the entries in ``cache`` and return it."""
    files = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in entries(cache)}
    man = {"format": 1, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           **versions(), "files": files}
    (cache / MANIFEST).write_text(json.dumps(man, indent=1, sort_keys=True))
    return man


def valid_entry(path: Path, expect: dict) -> str | None:
    """Why a downloaded entry must not be used, or None when it is good."""
    if not ENTRY.match(path.name):
        return "name has no cache key"
    if not path.is_file():
        return "missing"
    if path.stat().st_size != expect.get("bytes"):
        return "size differs from the manifest (partial download?)"
    if sha256(path) != expect.get("sha256"):
        return "SHA-256 differs from the manifest"
    import numpy as np

    try:
        with np.load(path) as z:
            if not ARRAYS <= set(z.files):
                return "arrays missing"
    except Exception as e:  # noqa: BLE001  (any unreadable file is rejected)
        return f"not a readable .npz ({type(e).__name__})"
    return None


def _fetch(repo: str, revision: str | None, dest: Path) -> None:
    """Copy the repository's files into ``dest``: a local folder, or a Hugging Face dataset."""
    if Path(repo).is_dir():
        for p in Path(repo).iterdir():
            if p.is_file():
                shutil.copy2(p, dest / p.name)
        return
    from huggingface_hub import snapshot_download

    snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=str(dest),
                      allow_patterns=["*.npz", MANIFEST])


def download(repo: str, out: Path, revision: str | None = None, log=print) -> dict:
    """Download, verify and install a shared cache into ``out``; returns counts."""
    out.mkdir(parents=True, exist_ok=True)
    counts = {"installed": 0, "already_there": 0, "rejected": 0}
    with tempfile.TemporaryDirectory(prefix="gt_cache_dl_", dir=out) as tmp:
        stage = Path(tmp)
        _fetch(repo, revision, stage)
        man_path = stage / MANIFEST
        if not man_path.exists():
            raise FileNotFoundError(f"{repo} has no {MANIFEST}; refusing to use unverified files")
        man = json.loads(man_path.read_text())
        here = versions()
        for name, expect in sorted(man.get("files", {}).items()):
            src, dst = stage / name, out / name
            if Path(name).name != name:     # no paths, only plain file names
                counts["rejected"] += 1
                log(f"  rejected {name}: not a plain file name")
                continue
            if dst.exists():
                counts["already_there"] += 1
                continue
            why = valid_entry(src, expect)
            if why:
                counts["rejected"] += 1
                log(f"  rejected {name}: {why}")
                continue
            os.replace(src, dst)   # same file system (the staging folder is inside out): atomic
            counts["installed"] += 1
        same = all(man.get(k) == v for k, v in here.items())
        counts["versions_match"] = same
        log(f"{counts['installed']} entries installed, {counts['already_there']} already there, "
            f"{counts['rejected']} rejected -> {out}")
        if not same:
            log(f"note: the cache was made with modo-sim {man.get('modo_version')} and MuJoCo "
                f"{man.get('mujoco_version')}; this machine has {here['modo_version']} and {here['mujoco_version']}. "
                "Those entries have other keys, so the benchmark will not use them and recomputes the rollouts.")
    return counts


def upload(cache: Path, repo: str, revision: str | None = None, message: str | None = None, log=print) -> dict:
    """Write the manifest and upload the complete entries and the manifest to ``repo``."""
    man = write_manifest(cache)
    names = list(man["files"]) + [MANIFEST]
    if Path(repo).is_dir():
        for n in names:
            shutil.copy2(cache / n, Path(repo) / n)
    else:
        from huggingface_hub import HfApi

        api = HfApi()   # reads HF_TOKEN from the environment; the token is never written anywhere
        api.create_repo(repo, repo_type="dataset", exist_ok=True)
        api.upload_folder(folder_path=str(cache), repo_id=repo, repo_type="dataset", revision=revision,
                          allow_patterns=names, commit_message=message or f"ground-truth cache, {len(man['files'])} "
                          f"entries, modo-sim {man['modo_version']}, MuJoCo {man['mujoco_version']}")
    log(f"uploaded {len(man['files'])} entries and {MANIFEST} to {repo}")
    return man


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="fetch, verify and install a shared cache (no token needed)")
    d.add_argument("--repo", required=True, help="Hugging Face dataset id, or a local folder")
    d.add_argument("--out", type=Path, default=Path(".modo_gt_cache"), help="the --gt-cache folder to fill")
    d.add_argument("--revision", default=None)
    u = sub.add_parser("upload", help="publish a finished cache (needs HF_TOKEN with write access)")
    u.add_argument("cache", type=Path, help="the --gt-cache folder")
    u.add_argument("--repo", required=True, help="Hugging Face dataset id, or a local folder")
    u.add_argument("--revision", default=None)
    u.add_argument("--message", default=None)
    a = p.parse_args(argv)
    try:
        if a.cmd == "download":
            download(a.repo, a.out, a.revision)
        else:
            upload(a.cache, a.repo, a.revision, a.message)
    except FileNotFoundError as e:
        print(f"error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
