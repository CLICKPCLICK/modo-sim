# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""scripts/gt_cache_sync.py (issue #260), with a local folder standing in for the Hugging Face Hub."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("gt_cache_sync", ROOT / "scripts" / "gt_cache_sync.py")
sync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync)

KW = dict(expert_eps=(0.0,), references=False, seeds=2, horizon=6, bootstrap=0)


@pytest.fixture(scope="module")
def filled_cache(tmp_path_factory) -> tuple[Path, dict]:
    from modo_sim.bench.fidelity import run_benchmark

    cache = tmp_path_factory.mktemp("cache")
    res = run_benchmark("frozen", gt_cache=cache, **KW)
    (cache / "half_written.npz.tmp").write_bytes(b"partial")
    return cache, res


def test_upload_writes_a_manifest_of_complete_entries(filled_cache, tmp_path):
    cache, _ = filled_cache
    hub = tmp_path / "hub"
    hub.mkdir()
    man = sync.upload(cache, str(hub), log=lambda *a: None)
    assert len(man["files"]) == 2 and all(n.endswith(".npz") for n in man["files"])
    assert not (hub / "half_written.npz.tmp").exists()
    stored = json.loads((hub / sync.MANIFEST).read_text())
    assert stored["files"] == man["files"] and stored["modo_version"] and stored["mujoco_version"]


def test_download_installs_verified_entries_that_the_benchmark_uses(filled_cache, tmp_path, monkeypatch):
    cache, res = filled_cache
    hub = tmp_path / "hub"
    hub.mkdir()
    sync.upload(cache, str(hub), log=lambda *a: None)
    out = tmp_path / "fresh"
    counts = sync.download(str(hub), out, log=lambda *a: None)
    assert counts["installed"] == 2 and counts["rejected"] == 0 and counts["versions_match"]
    assert sorted(p.name for p in out.iterdir()) == sorted(p.name for p in sync.entries(cache))
    # the benchmark now reads physics from the downloaded cache instead of simulating it
    from modo_sim.bench import protocol
    from modo_sim.bench.fidelity import run_benchmark

    def no_physics(*a, **k):
        raise AssertionError("physics was recomputed")

    monkeypatch.setattr(protocol, "run_ground_truth", no_physics)
    again = run_benchmark("frozen", gt_cache=out, **KW)
    assert again["policies"][0]["gt_final_coverage_per_seed"] == res["policies"][0]["gt_final_coverage_per_seed"]
    # a second download installs nothing new and overwrites nothing
    assert sync.download(str(hub), out, log=lambda *a: None)["already_there"] == 2


def test_partial_or_changed_files_are_never_used(filled_cache, tmp_path):
    cache, _ = filled_cache
    hub = tmp_path / "hub"
    hub.mkdir()
    sync.upload(cache, str(hub), log=lambda *a: None)
    names = sorted(json.loads((hub / sync.MANIFEST).read_text())["files"])
    data = (hub / names[0]).read_bytes()
    (hub / names[0]).write_bytes(data[: len(data) // 2])          # a partial download
    second = bytearray((hub / names[1]).read_bytes())
    second[-10] ^= 0xFF                                            # same size, different bytes
    (hub / names[1]).write_bytes(bytes(second))
    out = tmp_path / "out"
    log: list[str] = []
    counts = sync.download(str(hub), out, log=log.append)
    assert counts["installed"] == 0 and counts["rejected"] == 2
    assert not any(out.glob("*.npz"))
    assert any("partial download" in line for line in log) and any("SHA-256" in line for line in log)


def test_no_manifest_no_files(tmp_path):
    hub = tmp_path / "hub"
    hub.mkdir()
    (hub / "x__s1_h6_matched_0123456789ab.npz").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        sync.download(str(hub), tmp_path / "out", log=lambda *a: None)
    assert not any((tmp_path / "out").glob("*.npz"))


def test_entries_from_other_versions_are_flagged(filled_cache, tmp_path):
    cache, _ = filled_cache
    hub = tmp_path / "hub"
    hub.mkdir()
    sync.upload(cache, str(hub), log=lambda *a: None)
    man = json.loads((hub / sync.MANIFEST).read_text())
    man["mujoco_version"] = "0.0.1"
    (hub / sync.MANIFEST).write_text(json.dumps(man))
    log: list[str] = []
    counts = sync.download(str(hub), tmp_path / "out", log=log.append)
    assert counts["versions_match"] is False and any("recomputes the rollouts" in line for line in log)


def test_command_line(filled_cache, tmp_path):
    cache, _ = filled_cache
    hub = tmp_path / "hub"
    hub.mkdir()
    assert sync.main(["upload", str(cache), "--repo", str(hub)]) == 0
    assert sync.main(["download", "--repo", str(hub), "--out", str(tmp_path / "o")]) == 0
    empty = tmp_path / "empty_hub"
    empty.mkdir()
    assert sync.main(["download", "--repo", str(empty), "--out", str(tmp_path / "x")]) == 1
