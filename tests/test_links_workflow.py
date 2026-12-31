# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The link-check workflow (issue #177): relative links block a pull request, external ones only report."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WF = yaml.safe_load((ROOT / ".github/workflows/links.yml").read_text(encoding="utf-8"))


def _with(job: str) -> dict:
    return next(s["with"] for s in WF["jobs"][job]["steps"] if "lychee-action" in s.get("uses", ""))


def test_relative_links_block():
    w = _with("relative")
    assert "--offline" in w["args"] and w["fail"] is True
    assert not WF["jobs"]["relative"].get("continue-on-error")


def test_external_links_report_only():
    assert WF["jobs"]["external"]["continue-on-error"] is True
    w = _with("external")
    assert "--offline" not in w["args"] and w["fail"] is False


def test_config_exists_and_same_lychee_version():
    assert (ROOT / "lychee.toml").is_file()
    assert _with("relative")["lycheeVersion"] == _with("external")["lycheeVersion"]
