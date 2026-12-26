# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""World models from the Hugging Face Hub, with a mocked download (issue #158)."""
import hashlib

import pytest

torch = pytest.importorskip("torch")
hub_lib = pytest.importorskip("huggingface_hub")

from modo_sim.bench import hub  # noqa: E402
from modo_sim.bench.world_model_api import ModoWorldModelV0, load_world_model  # noqa: E402
from modo_sim.neural.world_model import ModoWorldModel  # noqa: E402


def test_parse_specs():
    assert hub.parse_hf_spec("hf://me/kit/world_model/wm.pt") == hub.HubSpec("me/kit", "world_model/wm.pt", None)
    assert hub.parse_hf_spec("hf://me/kit/wm.pt@abc123").revision == "abc123"
    for bad in ("hf://me/wm.pt", "hf://me//wm.pt", "hf://me/kit/wm.pt@", "me/kit/wm.pt"):
        with pytest.raises(ValueError):
            hub.parse_hf_spec(bad)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    ckpt = tmp_path / "wm.pt"
    ModoWorldModel().save(ckpt)
    calls = []

    def fake_download(repo_id, filename, revision=None):
        calls.append((repo_id, filename, revision))
        return str(ckpt)

    monkeypatch.setattr(hub_lib, "hf_hub_download", fake_download)
    return ckpt, calls


def test_load_world_model_downloads_and_uses_the_safe_loader(fake_hub, monkeypatch):
    ckpt, calls = fake_hub
    seen = []
    import modo_sim.checkpoints as ck

    real = ck.safe_load
    monkeypatch.setattr(ck, "safe_load", lambda *a, **k: seen.append(a[0]) or real(*a, **k))
    wm = load_world_model("hf://clickpclick/modo-fidelity-kit/world_model/wm.pt@deadbeef")
    assert isinstance(wm, ModoWorldModelV0)
    assert calls == [("clickpclick/modo-fidelity-kit", "world_model/wm.pt", "deadbeef")]
    assert seen and str(seen[0]) == str(ckpt)


def test_summary_records_repo_path_revision_and_hash(fake_hub):
    from modo_sim.bench.fidelity import run_benchmark

    ckpt, _ = fake_hub
    r = run_benchmark("hf://me/models/runs/wm.pt@v1", seeds=1, horizon=6, bootstrap=0)
    s = r["summary"]
    assert s["world_model_hf_repo"] == "me/models" and s["world_model_hf_path"] == "runs/wm.pt"
    assert s["world_model_hf_revision"] == "v1"
    assert s["world_model_sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
