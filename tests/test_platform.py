# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Tests for compute-platform recording in result summaries, validator, and registry (issue #641)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import types

import gymnasium
import mujoco
import numpy as np

from modo_sim.bench import platform as plat_mod
from modo_sim.bench.platform import PLATFORM_KEYS, collect_platform_info, cpu_model, torch_cpu_capability

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collect_platform_info_fields_and_json_serializable():
    info = collect_platform_info()
    assert set(info) == set(PLATFORM_KEYS)
    assert info["python"] == platform.python_version()
    assert info["numpy"] == np.__version__
    assert info["mujoco"] == mujoco.__version__
    assert info["gymnasium"] == gymnasium.__version__
    assert info["os"] == (platform.platform() or None)
    assert info["system"] == (platform.system() or None)
    assert info["release"] == (platform.release() or None)
    assert info["machine"] == (platform.machine() or None)
    assert info["cpu_count"] == os.cpu_count()
    assert info["cpu_model"] is None or isinstance(info["cpu_model"], str)
    assert info["processor"] is None or isinstance(info["processor"], str)

    try:
        import torch
    except ImportError:
        assert info["torch"] is None
        assert info["torch_cpu_capability"] is None
    else:
        assert info["torch"] == torch.__version__
        get_cap = getattr(getattr(getattr(torch, "backends", None), "cpu", None), "get_cpu_capability", None)
        expected_cap = None if get_cap is None else str(get_cap())
        assert info["torch_cpu_capability"] == expected_cap

    assert json.loads(json.dumps(info)) == info


def test_missing_torch_returns_null_without_crashing(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    info = collect_platform_info()
    assert info["torch"] is None
    assert info["torch_cpu_capability"] is None
    assert info["python"] == platform.python_version()
    assert info["numpy"] == np.__version__
    assert json.loads(json.dumps(info)) == info


def test_missing_torch_in_fresh_subprocess():
    code = (
        "import json, sys\n"
        "sys.modules['torch'] = None\n"
        "from modo_sim.bench.platform import collect_platform_info\n"
        "print(json.dumps(collect_platform_info()))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    assert set(info) == set(PLATFORM_KEYS)
    assert info["torch"] is None
    assert info["torch_cpu_capability"] is None
    assert info["python"] == platform.python_version()


def test_missing_optional_packages_and_unavailable_cpu_capability(monkeypatch):
    assert plat_mod._package_version("modo_nonexistent_pkg_xyz") is None

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.0.0-fake"  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(cpu=types.SimpleNamespace())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert torch_cpu_capability() is None
    assert collect_platform_info()["torch"] == "2.0.0-fake"
    assert collect_platform_info()["torch_cpu_capability"] is None

    def boom():
        raise RuntimeError("unsupported cpu backend")

    fake_torch.backends = types.SimpleNamespace(cpu=types.SimpleNamespace(get_cpu_capability=boom))  # type: ignore[attr-defined]
    assert torch_cpu_capability() is None


def test_cpu_model_linux_proc_cpuinfo_and_fallbacks(monkeypatch, tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Xeon(R) Test CPU\n",
                       encoding="utf-8")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(plat_mod, "_PROC_CPUINFO", cpuinfo)
    monkeypatch.setattr(platform, "processor", lambda: "x86_64")
    assert cpu_model() == "Intel(R) Xeon(R) Test CPU"

    # Missing /proc/cpuinfo falls back to platform.processor(), then platform.machine()
    monkeypatch.setattr(plat_mod, "_PROC_CPUINFO", tmp_path / "missing_cpuinfo")
    assert cpu_model() == "x86_64"
    monkeypatch.setattr(platform, "processor", lambda: "")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert cpu_model() == "aarch64"

    # macOS sysctl lookup
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="Apple M3 Max\n", stderr=""),
    )
    assert cpu_model() == "Apple M3 Max"


def test_short_fidelity_run_writes_platform_block(tmp_path):
    from modo_sim.bench.fidelity import run_benchmark
    from modo_sim.bench.verify import verify

    vr = _load_script("validate_results")
    result = run_benchmark("frozen", expert_eps=(0.0,), seeds=1, horizon=10, bootstrap=0, verbose=False)
    out_file = tmp_path / "short_run.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    s = loaded["summary"]
    assert "platform" in s
    p = s["platform"]
    assert set(p) == set(PLATFORM_KEYS)
    assert p["python"] == platform.python_version()
    assert p["mujoco"] == s["mujoco_version"]
    assert p["torch"] == s["torch_version"]
    assert p["cpu_count"] == os.cpu_count()
    assert vr.check_fidelity(loaded) == []
    assert verify(loaded) == []


def test_validator_accepts_legacy_and_new_platform_and_rejects_invalid(tmp_path):
    vr = _load_script("validate_results")
    base = {
        "summary": {"seeds": 2, "spearman": 0.5},
        "policies": [{
            "policy": "a",
            "gt_final_coverage": 0.5,
            "wm_final_coverage": 0.4,
            "gt_final_coverage_per_seed": [0.4, 0.6],
            "wm_final_coverage_per_seed": [0.3, 0.5],
        }],
    }
    with_platform = json.loads(json.dumps(base))
    with_platform["summary"]["platform"] = collect_platform_info()

    no_torch = json.loads(json.dumps(with_platform))
    no_torch["summary"]["platform"]["torch"] = None
    no_torch["summary"]["platform"]["torch_cpu_capability"] = None

    bad_type = json.loads(json.dumps(base))
    bad_type["summary"]["platform"] = "linux"

    bad_fields = json.loads(json.dumps(base))
    bad_fields["summary"]["platform"] = {"torch": 2.5, "cpu_count": -4}

    bad_bool_cores = json.loads(json.dumps(base))
    bad_bool_cores["summary"]["platform"] = {"cpu_count": True}

    (tmp_path / "t").mkdir()
    files = {
        "t/legacy.json": base,
        "t/with_platform.json": with_platform,
        "t/no_torch.json": no_torch,
        "t/bad_type.json": bad_type,
        "t/bad_fields.json": bad_fields,
        "t/bad_bool_cores.json": bad_bool_cores,
    }
    for rel, doc in files.items():
        (tmp_path / rel).write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "registry.json").write_text(
        json.dumps({"files": [{"path": rel} for rel in sorted(files)]}),
        encoding="utf-8",
    )

    problems = "\n".join(vr.validate(tmp_path))
    assert "t/legacy.json" not in problems
    assert "t/with_platform.json" not in problems
    assert "t/no_torch.json" not in problems
    assert "t/bad_type.json: summary.platform must be a JSON object" in problems
    assert "t/bad_fields.json: summary.platform.torch must be a string or null" in problems
    assert "t/bad_fields.json: summary.platform.cpu_count" in problems
    assert "t/bad_bool_cores.json: summary.platform.cpu_count" in problems


def test_registry_accepts_legacy_and_new_platform_files(tmp_path):
    brr = _load_script("build_results_registry")
    (tmp_path / "push_t").mkdir()
    (tmp_path / "push_t" / "legacy.json").write_text(
        json.dumps({"summary": {"protocol": "1.0"}, "policies": []}), encoding="utf-8",
    )
    (tmp_path / "push_t" / "linux_run.json").write_text(
        json.dumps({
            "summary": {
                "protocol": "1.0",
                "platform": {
                    "os": "Linux-6.1-x86_64",
                    "cpu_model": "Intel(R) Xeon(R) Gold 6462C",
                    "torch_cpu_capability": "AVX-512",
                },
            },
            "policies": [],
        }),
        encoding="utf-8",
    )
    (tmp_path / "push_t" / "macos_no_torch.json").write_text(
        json.dumps({
            "summary": {
                "protocol": "1.0",
                "platform": {
                    "os": "macOS-15.0-arm64",
                    "cpu_model": "Apple M3",
                    "torch_cpu_capability": None,
                },
            },
            "policies": [],
        }),
        encoding="utf-8",
    )

    reg = brr.build(tmp_path)
    by_path = {e["path"]: e for e in reg["files"]}
    assert "platform" not in by_path["push_t/legacy.json"]
    assert by_path["push_t/linux_run.json"]["platform"] == {
        "os": "Linux-6.1-x86_64",
        "cpu_model": "Intel(R) Xeon(R) Gold 6462C",
        "torch_cpu_capability": "AVX-512",
    }
    assert by_path["push_t/macos_no_torch.json"]["platform"] == {
        "os": "macOS-15.0-arm64",
        "cpu_model": "Apple M3",
        "torch_cpu_capability": None,
    }
