# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Every repository file named in the main docs exists (scripts/check_doc_references.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_doc_references", ROOT / "scripts" / "check_doc_references.py")
refs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refs)


def test_brace_expansion_pairs_equal_groups():
    # as in research/results/README.md: pp_{random,mix20,big}_s{1,2}_run80{a,b} pairs s1 with 80a, s2 with 80b
    got = refs.expand("pp_{r,m,b}_s{1,2}_run80{a,b}.json")
    assert sorted(got) == sorted(f"pp_{k}_s{s}_run80{r}.json" for k in "rmb" for s, r in (("1", "a"), ("2", "b")))
    assert refs.expand("plain.json") == ["plain.json"]


def test_docs_name_only_files_that_exist():
    assert refs.missing() == []


def test_a_missing_result_is_reported(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "research" / "results").mkdir(parents=True)
    (tmp_path / "README.md").write_text("see `research/results/push_t/run99z.json`\n")
    assert refs.missing(tmp_path) == [("README.md", "research/results/push_t/run99z.json")]
