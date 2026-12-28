# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Size limits for tracked files (issue #459): scripts/check_file_sizes.py passes on the repository and catches
oversized files, stored notebook outputs and stale allow-list entries."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_file_sizes", ROOT / "scripts" / "check_file_sizes.py")
assert _spec is not None and _spec.loader is not None
cfs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfs)


def test_repository_is_within_the_limits():
    found = cfs.problems() + cfs.stale_allowances()
    assert not found, "\n".join(found)


def test_kinds():
    assert cfs.kind("research/results/push_t/x.json") == "result"
    assert cfs.kind("docs/demo/runs.json") == "other"
    assert cfs.kind("research/notebooks/a.ipynb") == "notebook"
    assert cfs.kind("docs/assets/a.GIF") == "image" and cfs.kind("docs/demo/videos/a.mp4") == "image"
    assert cfs.kind("modo_sim/physics/assets/so_arm100/assets/Base.stl") == "mesh"


def _nb(path: Path, outputs: list) -> None:
    path.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["1"], "outputs": outputs,
                                           "metadata": {}, "execution_count": None}],
                                "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")


def test_oversized_files_and_notebook_outputs_are_reported(tmp_path):
    (tmp_path / "research" / "results").mkdir(parents=True)
    (tmp_path / "research" / "results" / "big.json").write_bytes(b"0" * (cfs.LIMITS_KB["result"] * 1024 + 1))
    (tmp_path / "small.json").write_bytes(b"0" * 1024)
    (tmp_path / "pic.png").write_bytes(b"0" * (cfs.LIMITS_KB["image"] * 1024 + 1))
    _nb(tmp_path / "clean.ipynb", [])
    _nb(tmp_path / "dirty.ipynb", [{"output_type": "stream", "name": "stdout", "text": ["hi"]}])
    (tmp_path / "broken.ipynb").write_text("{not json", encoding="utf-8")
    files = ["research/results/big.json", "small.json", "pic.png", "clean.ipynb", "dirty.ipynb", "broken.ipynb",
             "deleted.txt"]
    found = cfs.problems(tmp_path, files)
    joined = "\n".join(found)
    assert len(found) == 4, joined
    assert "big.json" in joined and "result limit" in joined
    assert "pic.png" in joined and "image limit" in joined
    assert "dirty.ipynb: 1 code cell(s) have stored outputs" in joined and "broken.ipynb: not a valid" in joined
    assert "small.json" not in joined and "clean.ipynb" not in joined


def test_allow_list_caps_growth(tmp_path, monkeypatch):
    monkeypatch.setattr(cfs, "ALLOWED", {"a.gif": (600, "test")})
    (tmp_path / "a.gif").write_bytes(b"0" * (550 * 1024))
    assert cfs.problems(tmp_path, ["a.gif"]) == [] and cfs.stale_allowances(tmp_path) == []
    (tmp_path / "a.gif").write_bytes(b"0" * (601 * 1024))
    assert "allowed up to 600 KB: test" in cfs.problems(tmp_path, ["a.gif"])[0]
    (tmp_path / "a.gif").write_bytes(b"0" * 1024)
    assert "remove the entry" in cfs.stale_allowances(tmp_path)[0]
    (tmp_path / "a.gif").unlink()
    assert "not in the repository" in cfs.stale_allowances(tmp_path)[0]


def test_tracked_files_without_git(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "b.pyc").write_text("x")
    assert cfs.tracked_files(tmp_path) == ["a.txt"]


def test_cli(capsys):
    assert cfs.main(["--report"]) == 0
    out = capsys.readouterr().out
    assert "0 file size problem(s)" in out and "result (limit" in out
