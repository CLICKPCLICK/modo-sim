# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Checkpoints load with weights_only=True; full unpickling happens only where the code says why."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim import checkpoints  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# The only places allowed to unpickle fully: the explicit trusted helpers.
ALLOWED_UNSAFE = {("modo_sim/checkpoints.py", "load_checkpoint"), ("modo_sim/checkpoints.py", "trusted_resume_load")}


def _torch_load_calls(path: Path):
    """Each ``torch.load(...)`` call with its innermost enclosing function and its ``weights_only`` argument."""
    tree = ast.parse(path.read_text(encoding="utf-8"))

    def visit(node, fn):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr == "load"
                    and isinstance(child.func.value, ast.Name) and child.func.value.id == "torch"):
                yield fn, child.lineno, {k.arg: k.value for k in child.keywords}.get("weights_only")
            yield from visit(child, inner)

    yield from visit(tree, "<module>")


def test_no_unsafe_torch_load_outside_the_trusted_helpers():
    bad = []
    for sub in ("modo_sim", "benchmarks", "scripts", "training"):
        for path in (ROOT / sub).rglob("*.py"):
            rel = path.relative_to(ROOT).as_posix()
            for fn, line, wo in _torch_load_calls(path):
                if (rel, fn) in ALLOWED_UNSAFE:
                    continue
                if not (isinstance(wo, ast.Constant) and wo.value is True):
                    bad.append(f"{rel}:{line} ({fn})")
    assert not bad, "torch.load without weights_only=True: " + ", ".join(sorted(set(bad)))


def test_save_checkpoint_round_trips_numpy_values_safely(tmp_path):
    p = checkpoints.save_checkpoint({"state_dict": {"w": torch.ones(2)}, "x_mu": np.arange(3, dtype=np.float32),
                                     "scale": np.float64(0.5), "losses": [1.0, 2.0]}, tmp_path / "c.pt")
    st = checkpoints.safe_load(p)
    assert np.allclose(np.asarray(st["x_mu"]), [0, 1, 2]) and st["scale"] == 0.5


def test_old_format_needs_trust_and_convert_fixes_it(tmp_path, monkeypatch):
    old = tmp_path / "old.pt"
    torch.save({"state_dict": {"w": torch.ones(2)}, "x_mu": np.arange(3, dtype=np.float32)}, old)
    monkeypatch.delenv(checkpoints.TRUST_ENV, raising=False)
    with pytest.raises(RuntimeError, match="convert"):
        checkpoints.load_checkpoint(old)
    with pytest.warns(UserWarning):
        st = checkpoints.load_checkpoint(old, trust=True)
    assert np.allclose(st["x_mu"], [0, 1, 2])
    new = checkpoints.convert(old, tmp_path / "new.pt")
    assert np.allclose(np.asarray(checkpoints.safe_load(new)["x_mu"]), [0, 1, 2])
