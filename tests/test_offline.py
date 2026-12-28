# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Offline mode (issue #494): with MODO_OFFLINE=1 nothing is downloaded, cached files are used, and a missing file
gives an error that names it. Uses a fake Hugging Face cache; no network."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("huggingface_hub")

from modo_sim import offline  # noqa: E402

REPO = "clickpclick/modo-fidelity-kit"
REV = "a" * 40


def fake_cache(root: Path, files: dict[str, bytes], repo: str = REPO) -> Path:
    """The layout huggingface_hub reads: models--owner--repo/{refs/main, snapshots/<rev>/...}."""
    d = root / f"models--{repo.replace('/', '--')}"
    (d / "refs").mkdir(parents=True)
    (d / "refs" / "main").write_text(REV)
    for name, data in files.items():
        p = d / "snapshots" / REV / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


@pytest.fixture
def offline_on(monkeypatch):
    monkeypatch.setenv("MODO_OFFLINE", "1")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


@pytest.mark.parametrize("env,expected", [({}, False), ({"MODO_OFFLINE": "1"}, True), ({"HF_HUB_OFFLINE": "true"}, True),
                                          ({"MODO_OFFLINE": "0"}, False), ({"MODO_OFFLINE": "yes"}, True)])
def test_is_offline(monkeypatch, env, expected):
    for v in offline.OFFLINE_VARIABLES:
        monkeypatch.delenv(v, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert offline.is_offline() is expected


def test_cached_files_are_used_offline(tmp_path, offline_on):
    cache = fake_cache(tmp_path, {"config.json": b"{}", "policies/a.pt": b"x"})
    assert offline.fetch_file(REPO, "config.json", cache_dir=cache).read_bytes() == b"{}"
    folder = offline.fetch_files(REPO, ["config.json", "policies/a.pt"], cache_dir=cache)
    assert (folder / "policies" / "a.pt").read_bytes() == b"x"


def test_missing_files_are_named(tmp_path, offline_on):
    cache = fake_cache(tmp_path, {"config.json": b"{}"})
    with pytest.raises(offline.MissingAssetError) as e:
        offline.fetch_files(REPO, ["config.json", "policies/a.pt", "policies/b.pt"], cache_dir=cache)
    msg = str(e.value)
    assert "offline mode: 2 file(s) of clickpclick/modo-fidelity-kit" in msg
    assert "policies/a.pt, policies/b.pt" in msg and "modo-eval prefetch" in msg and "MODO_OFFLINE" in msg
    assert e.value.files == ["policies/a.pt", "policies/b.pt"] and isinstance(e.value, FileNotFoundError)
    with pytest.raises(offline.MissingAssetError, match="world_model/wm.pt"):
        offline.fetch_file(REPO, "world_model/wm.pt", cache_dir=cache)
    with pytest.raises(offline.MissingAssetError, match="other/repo@v1"):
        offline.fetch_file("other/repo", "x.pt", revision="v1", cache_dir=cache)


def test_local_dir_offline(tmp_path, offline_on):
    kit = tmp_path / "kit"
    (kit / "policies").mkdir(parents=True)
    (kit / "config.json").write_text("{}")
    assert offline.fetch_files(REPO, ["config.json"], local_dir=kit) == kit
    with pytest.raises(offline.MissingAssetError, match=r"policies/a.pt.*copy them into"):
        offline.fetch_files(REPO, ["config.json", "policies/a.pt"], local_dir=kit)


def test_online_call_is_unchanged(monkeypatch):
    """Without offline mode the download call gets exactly the arguments it got before."""
    import huggingface_hub

    for v in offline.OFFLINE_VARIABLES:
        monkeypatch.delenv(v, raising=False)
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return "/x"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    assert offline.fetch_file(REPO, "config.json", "main") == Path("/x")
    assert seen == {"repo_id": REPO, "filename": "config.json", "revision": "main"}


def test_modo_eval_offline_names_the_missing_kit_files(tmp_path):
    """modo-eval with an empty cache in offline mode stops before any rollout and names the kit files."""
    env = {**os.environ, "MODO_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path / "empty"), "HF_HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "-m", "modo_sim.cli", "--world-model", "oracle", "--track", "quick",
                        "--seeds", "1", "--skip-check", "--out", str(tmp_path / "r.json")],
                       capture_output=True, text=True, timeout=300, env=env, cwd=tmp_path)
    assert r.returncode != 0
    assert "offline mode" in r.stderr and "policies/dp_pusht_state_step10000.pt" in r.stderr, r.stderr[-2000:]
    assert "modo-eval prefetch" in r.stderr and not (tmp_path / "r.json").exists()


def test_prefetch(monkeypatch, capsys):
    from modo_sim import cli

    for v in offline.OFFLINE_VARIABLES:
        monkeypatch.delenv(v, raising=False)
    calls = []
    monkeypatch.setattr(cli, "download_kit", lambda track, need_wm, kit_dir: calls.append((track, need_wm)) or
                        Path("/cache/kit"))
    assert cli.main(["prefetch", "--track", "quick", "mixed", "--world-model", "kit"]) == 0
    assert calls == [("quick", True), ("mixed", False)]
    assert "work offline" in capsys.readouterr().out
    monkeypatch.setenv("MODO_OFFLINE", "1")
    assert cli.main(["prefetch"]) == 1
    with pytest.raises(SystemExit):
        monkeypatch.delenv("MODO_OFFLINE")
        cli.main(["prefetch", "--world-model", "my_wm.pt"])


def test_doctor_reads_modo_offline(monkeypatch):
    from modo_sim import doctor

    monkeypatch.setenv("MODO_OFFLINE", "1")
    monkeypatch.setattr(doctor, "_kit_cached", lambda: False)
    row = doctor.check_offline()
    assert row.status == doctor.FAIL and "modo-eval prefetch" in row.fix
