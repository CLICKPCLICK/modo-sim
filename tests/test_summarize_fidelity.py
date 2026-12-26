# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Output formats of the Fidelity Benchmark summary (issue #181)."""
import csv
import importlib.util
import io
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sf", ROOT / "scripts" / "summarize_fidelity.py")
sf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sf)

MARKDOWN = """\
| Metric | Big (n=2) | Oracle |
| --- | --- | --- |
| Spearman | 0.60 ± 0.14 | 0.90 |
| Pearson | 0.60 ± 0.14 | 0.90 |
| Mean absolute coverage gap | 0.600 ± 0.141 | 0.900 |
| MMRV (lower is better) | 0.600 ± 0.141 | 0.900 |
| Diffusion Policy replay error, 50 steps (cm) | 2.0 ± 0.0 | 2.0 |
| Diffusion Policy replay error, 100 steps (cm) | 3.0 ± 0.0 | 3.0 |
"""


@pytest.fixture
def table(tmp_path, monkeypatch, capsys):
    def run(*extra: str) -> str:
        files = []
        for i, value in enumerate((0.5, 0.7, 0.9)):
            f = tmp_path / f"{i}.json"
            f.write_text(json.dumps({
                "summary": dict.fromkeys(("spearman", "pearson", "mean_abs_gap", "mmrv"), value),
                "policies": [{"policy": "dp1", "replay_t_err_cm@10/50/100": [1.0, 2.0, 3.0]}],
            }))
            files.append(str(f))
        argv = ["summarize_fidelity.py", "--group", "Big", *files[:2], "--ref", "Oracle", files[2], *extra]
        monkeypatch.setattr("sys.argv", argv)
        sf.main()
        return capsys.readouterr().out
    return run


def _cells() -> list[list[str]]:
    lines = MARKDOWN.splitlines()
    return [line.strip("| ").split(" | ") for line in [lines[0], *lines[2:]]]


def test_default_is_the_markdown_table(table):
    assert table() == table("--format", "md") == MARKDOWN


def test_csv_reads_back_as_the_same_cells(table):
    out = table("--format", "csv")
    assert '"Diffusion Policy replay error, 50 steps (cm)",' in out
    assert list(csv.reader(io.StringIO(out))) == _cells()


def test_text_lines_up_the_columns(table):
    lines = table("--format", "text").splitlines()
    assert "|" not in "".join(lines)
    for i, column in enumerate(zip(*_cells())):
        start = lines[0].index(_cells()[0][i])
        assert all(line[start:].startswith(cell) for line, cell in zip(lines, column))
