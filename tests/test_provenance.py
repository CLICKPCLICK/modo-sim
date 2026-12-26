# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Every outside dataset, model or code base the scripts load is listed in DATA_PROVENANCE.md (audit P2-17)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = ["scripts/real2sim", "benchmarks/external", "modo_sim", "examples", "research/notebooks"]
OWN = {"clickpclick", "CLICKPCLICK"}
# owner/name strings that are not outside sources (paths, placeholders in docs)
IGNORE = {"local/modo", "owner/repo", "runs/real_pusht"}
PATTERNS = [
    re.compile(r"https?://(?:huggingface\.co/(?:datasets/|spaces/)?|github\.com/)([\w.-]+/[\w.-]+)"),
    re.compile(r"""REPO\s*=\s*['"]([\w.-]+/[\w.-]+)['"]"""),
    re.compile(r"""torch\.hub\.load\(\s*f?['"]([\w.-]+/[\w.-]+?)(?::[^'"]*)?['"]"""),
    re.compile(r"""(?:snapshot_download|hf_hub_download|load_dataset|LeRobotDataset)\(\s*['"]([\w.-]+/[\w.-]+)['"]"""),
]


def outside_sources() -> dict[str, str]:
    found: dict[str, str] = {}
    for sub in SCAN:
        for path in (ROOT / sub).rglob("*"):
            if path.suffix not in {".py", ".ipynb", ".sh"} or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pat in PATTERNS:
                for m in pat.finditer(text):
                    src = m.group(1).rstrip(".").removesuffix(".git")
                    owner = src.split("/")[0]
                    if owner in OWN or src in IGNORE or src.startswith(("local/", "{")):
                        continue
                    found.setdefault(src, str(path.relative_to(ROOT)))
    return found


def test_every_outside_source_is_in_the_provenance_table():
    table = (ROOT / "DATA_PROVENANCE.md").read_text(encoding="utf-8")
    missing = {s: where for s, where in outside_sources().items() if s.split("/")[0] + "/" + s.split("/")[1]
               not in table}
    assert not missing, f"add these to DATA_PROVENANCE.md: {missing}"


def test_the_scan_finds_the_known_sources():
    found = outside_sources()
    for s in ("lerobot/columbia_cairlab_pusht_real", "swarajgosavi/kikobot_pusht_real_v2", "facebookresearch/dinov2"):
        assert s in found, s
