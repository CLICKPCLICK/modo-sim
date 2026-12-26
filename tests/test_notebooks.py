# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Validate the tutorial notebooks without executing them."""

from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").rglob("*.ipynb"))


def test_tutorial_notebooks_exist():
    assert NOTEBOOKS, "No tutorial notebooks found under notebooks/"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[path.name for path in NOTEBOOKS])
def test_tutorial_notebook(path):
    relative = path.relative_to(ROOT).as_posix()
    try:
        with path.open(encoding="utf-8") as stream:
            notebook = nbformat.read(stream, as_version=4)
        nbformat.validate(notebook)
    except nbformat.ValidationError as error:
        location = list(error.absolute_path)
        cell = f" cell {location[1]}" if location[:1] == ["cells"] and len(location) > 1 else ""
        pytest.fail(f"{relative}{cell}: {error.message}")
    except nbformat.reader.NotJSONError as error:
        pytest.fail(f"{relative}: {error}")

    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            assert cell.outputs == [], f"{relative} cell {index}: has outputs"
            assert cell.execution_count is None, f"{relative} cell {index}: has an execution count"
