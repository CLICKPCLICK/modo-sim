# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Dataset checksum manifest and verify command (issue #142)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from modo_sim.data import MANIFEST_NAME, episode_path, load_episode, main, verify_manifest, write_manifest

ROOT = Path(__file__).resolve().parents[1]


def _fake_dataset(d: Path, seeds=(0, 1, 1001)):
    for s in seeds:
        p = episode_path(d, s)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, states=np.full((3, 11), s, np.float32), actions=np.zeros((2, 2), np.float32))
    return d


def test_fresh_manifest_verifies_and_one_changed_byte_fails(tmp_path, capsys):
    d = _fake_dataset(tmp_path / "ds")
    m = write_manifest(d)
    assert m["num_files"] == 3 and set(m["files"]) == {"chunk_000/episode_000000.npz", "chunk_000/episode_000001.npz",
                                                       "chunk_001/episode_001001.npz"}
    assert verify_manifest(d) == [] and main(["verify", str(d)]) == 0
    f = episode_path(d, 1)
    b = bytearray(f.read_bytes())
    b[len(b) // 2] ^= 0x01
    f.write_bytes(bytes(b))
    assert verify_manifest(d) == ["checksum differs: chunk_000/episode_000001.npz"]
    assert main(["verify", str(d)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_missing_truncated_and_unlisted_files(tmp_path):
    d = _fake_dataset(tmp_path / "ds")
    write_manifest(d)
    episode_path(d, 0).unlink()
    f = episode_path(d, 1001)
    f.write_bytes(f.read_bytes()[:-5])
    _fake_dataset(d, seeds=(7,))
    problems = verify_manifest(d)
    assert "missing: chunk_000/episode_000000.npz" in problems
    assert any(p.startswith("size differs: chunk_001/episode_001001.npz") for p in problems)
    assert "not in the manifest: chunk_000/episode_000007.npz" in problems


def test_no_manifest_and_write_flag(tmp_path):
    d = _fake_dataset(tmp_path / "ds")
    assert len(verify_manifest(d)) == 1 and "no manifest.json" in verify_manifest(d)[0]
    assert main(["verify", str(d)]) == 1
    assert main(["verify", str(d), "--write"]) == 0
    assert json.loads((d / MANIFEST_NAME).read_text())["num_files"] == 3
    assert main(["verify", str(d)]) == 0
    assert load_episode(episode_path(d, 1))["states"][0, 0] == 1   # episodes load as before


def test_generator_writes_a_verifiable_manifest(tmp_path):
    out = tmp_path / "gen"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "generate_dataset.py"), "--policy", "random",
                        "--episodes", "1", "--first-seed", "500000", "--max-steps", "3", "--workers", "1",
                        "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    assert (out / MANIFEST_NAME).exists() and verify_manifest(out) == []
    r = subprocess.run([sys.executable, "-m", "modo_sim.data", "verify", str(out)], capture_output=True, text=True)
    assert r.returncode == 0 and "OK: 1 episode files" in r.stdout
