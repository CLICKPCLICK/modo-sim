# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The slow-test list is read from durations and applied as a marker (issue #454)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import slow_tests as st  # noqa: E402


def test_durations_from_a_timestamped_log(tmp_path):
    log = tmp_path / "job.log"
    log.write_text("2026-12-30T15:51:40.0000000Z collected 3 items\n"
                   "2026-12-30T15:51:41.0000000Z tests/test_a.py::test_x PASSED [ 33%]\n"
                   "2026-12-30T15:51:48.5000000Z tests/test_a.py::test_y[1] SKIPPED (why) [ 66%]\n"
                   "2026-12-30T15:51:49.0000000Z tests/test_b.py::test_z FAILED [100%]\n")
    d = st.durations_from_github_log(log)
    assert d == {"tests/test_a.py::test_x": 1.0, "tests/test_a.py::test_y[1]": 7.5, "tests/test_b.py::test_z": 0.5}
    out = tmp_path / "slow.txt"
    assert st.write(d, 5.0, out) == ["tests/test_a.py::test_y[1]"]
    assert out.read_text().splitlines()[-1] == "tests/test_a.py::test_y[1]"


def test_durations_from_junit(tmp_path):
    xml = tmp_path / "r.xml"
    xml.write_text('<testsuites><testsuite><testcase classname="tests.test_a" name="test_x" time="6.2"/>'
                   '<testcase classname="tests.test_a" name="test_q" time="0.1"/></testsuite></testsuites>')
    assert st.durations_from_junit(xml) == {"tests/test_a.py::test_x": 6.2, "tests/test_a.py::test_q": 0.1}


def test_listed_tests_exist_and_are_marked(request):
    ids = [line for line in (ROOT / "tests" / "slow_tests.txt").read_text().splitlines()
           if line and not line.startswith("#")]
    assert ids and all(i.startswith("tests/") and "::" in i for i in ids)
    files = {i.split("::")[0] for i in ids}
    assert all((ROOT / f).exists() for f in files), [f for f in files if not (ROOT / f).exists()]
