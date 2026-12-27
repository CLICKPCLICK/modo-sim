# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Shared stop-and-resume helper (modo_sim.bench.resume, issue #480)."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import exploitability as ex  # noqa: E402
from benchmarks import velocity_factorial as vf  # noqa: E402
from modo_sim.bench import checkpoint, resume  # noqa: E402
from modo_sim.bench.resume import MANIFEST, PartStore, StoppedEarly, write_json  # noqa: E402

SMALL = {"horizon": 12, "plan": 4, "execute": 4, "budgets": [(8, 1), (4, 2)]}


def square_units(store, n):
    return [store.get_or_run(f"u{i:03d}", lambda i=i: {"i": i, "sq": i * i}) for i in range(n)]


def test_one_import_location_for_both_stores():
    for name in ("Checkpoint", "StoppedEarly", "add_resume_options", "atomic_write", "bounded_jobs",
                 "code_identity", "command", "file_identity"):
        assert getattr(resume, name) is getattr(checkpoint, name)


def test_interrupted_and_resumed_equals_uninterrupted(tmp_path):
    full = square_units(PartStore(tmp_path / "full", {"n": 6}), 6)
    stopped = PartStore(tmp_path / "run", {"n": 6}, deadline=0.0)       # the budget is already used up
    with pytest.raises(StoppedEarly):
        square_units(stopped, 6)
    assert stopped.keys() == ["u000"]                                    # the finished unit was kept
    calls = []
    again = PartStore(tmp_path / "run", {"n": 6})

    def counted(i):
        calls.append(i)
        return {"i": i, "sq": i * i}

    resumed = [again.get_or_run(f"u{i:03d}", lambda i=i: counted(i)) for i in range(6)]
    assert resumed == full and calls == [1, 2, 3, 4, 5]
    assert again.merge(f"u{i:03d}" for i in range(6)) == full


def test_other_settings_are_refused_and_merge_names_missing_parts(tmp_path):
    store = PartStore(tmp_path, {"model": "a", "horizon": 60})
    store.put("x", 1)
    with pytest.raises(ValueError, match="horizon"):
        PartStore(tmp_path, {"model": "a", "horizon": 30})
    assert PartStore(tmp_path, {"horizon": 60, "model": "a"}).get("x") == 1     # key order does not matter
    with pytest.raises(KeyError, match="y"):
        store.merge(["x", "y"])
    with pytest.raises(ValueError, match="part key"):
        store.path("../escape")


def test_legacy_folder_is_adopted_or_refused(tmp_path):
    (tmp_path / "a.json").write_text("[1]")
    with pytest.raises(ValueError, match="manifest"):
        PartStore(tmp_path, {"s": 1}, adopt_legacy=False)
    logs = []
    store = PartStore(tmp_path, {"s": 1}, log=logs.append)
    assert store.get("a") == [1] and (tmp_path / MANIFEST).exists() and "adopting 1" in logs[0]
    store.remove()
    assert not tmp_path.exists()


def test_write_json_matches_write_text_and_failed_write_keeps_old_file(tmp_path, monkeypatch):
    obj = {"b": [1.5, None], "a": "x"}
    (tmp_path / "ref.json").write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    write_json(tmp_path / "new.json", obj, newline=True)
    if sys.platform != "win32":
        assert (tmp_path / "new.json").read_bytes() == (tmp_path / "ref.json").read_bytes()
    write_json(tmp_path / "new.json", {"old": True})

    monkeypatch.setattr("os.fsync", lambda fd: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        write_json(tmp_path / "new.json", {"new": True})
    assert json.loads((tmp_path / "new.json").read_text()) == {"old": True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.json", "ref.json"]   # no temporary left


def test_exploitability_interrupted_and_resumed_equals_uninterrupted(tmp_path, monkeypatch):
    log = lambda m: None  # noqa: E731
    full = ex.run("oracle", tmp_path / "full", seeds=2, log=log, **SMALL)

    original, calls = ex.run_episode, []

    def stops_after_two(*a, **k):
        if len(calls) == 2:
            raise KeyboardInterrupt("session ended")
        calls.append(1)
        return original(*a, **k)

    monkeypatch.setattr(ex, "run_episode", stops_after_two)
    with pytest.raises(KeyboardInterrupt):
        ex.run("oracle", tmp_path / "run", seeds=2, log=log, **SMALL)
    assert not (tmp_path / "run" / "exploitability.json").exists()
    assert len(list((tmp_path / "run" / "episodes").glob("*.json"))) == 2

    monkeypatch.setattr(ex, "run_episode", original)
    resumed = ex.run("oracle", tmp_path / "run", seeds=2, log=log, **SMALL)
    assert resumed == full
    assert (tmp_path / "run" / "exploitability.json").read_bytes() == \
        (tmp_path / "full" / "exploitability.json").read_bytes()

    with pytest.raises(ValueError, match="horizon"):                    # a changed setting is not mixed in
        ex.run("oracle", tmp_path / "run", seeds=2, log=log, **{**SMALL, "horizon": 16})


def _cell(policies, gt, wm):
    return {"policies": [{"policy": p, "gt_final_coverage_per_seed": g, "wm_final_coverage_per_seed": w}
                         for p, g, w in zip(policies, gt, wm)]}


def test_velocity_factorial_output_is_unchanged(tmp_path):
    names = ["a", "b", "c"]
    gt = [[0.99, 0.2, 0.97, 0.1], [0.5, 0.96, 0.3, 0.98], [0.1, 0.2, 0.99, 0.97]]
    files = {}
    for k, wm in {"tt": gt, "ff": [[0.2, 0.99, 0.97, 0.1], [0.96, 0.96, 0.3, 0.1], gt[2]]}.items():
        files[k] = tmp_path / f"{k}.json"
        files[k].write_text(json.dumps(_cell(names, gt, wm)))
    out = tmp_path / "out.json"
    assert vf.main(["--cell", f"m:true:true={files['tt']}", "--cell", f"m:fd:fd={files['ff']}",
                    "--resamples", "50", "--out", str(out)]) == 0
    expected = vf.analyse({"m": {("true", "true"): str(files["tt"]), ("fd", "fd"): str(files["ff"])}}, 50)
    if sys.platform != "win32":
        assert out.read_text(encoding="utf-8") == json.dumps(expected, indent=1) + "\n"
