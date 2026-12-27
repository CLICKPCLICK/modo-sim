# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Safe checkpoint loading.

Every checkpoint Modo writes is a plain dict of tensors, numbers, strings, lists and dicts, so it loads with
``torch.load(..., weights_only=True)``, which refuses to run code stored in the file. A checkpoint that needs
arbitrary Python objects is refused with a clear message: a ``.pt`` file from someone else can execute code
when unpickled, so only convert files you trust (re-save them as ``{"state_dict": ..., "cfg": {...}}``).

``load_checkpoint`` reads a file with ``weights_only=True`` and only falls back to full unpickling when the
caller passes ``trust=True`` or sets ``MODO_TRUST_CHECKPOINTS=1``, with a warning. ``load_resume_state`` is
for a training run reading back its own resume file (optimiser and RNG states), never for a downloaded file.
``python -m modo_sim.checkpoints convert IN OUT`` re-saves a trusted old file in the safe format.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any


def safe_load(path, map_location="cpu"):
    """``torch.load`` with ``weights_only=True`` and an explanatory error if the file needs more."""
    import pickle

    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, AttributeError, TypeError) as e:
        raise RuntimeError(
            f"{Path(path)} holds Python objects beyond tensors and plain containers, so it was not loaded "
            "(unpickling such a file can run code). If you trust the file, re-save it as a dict of a state_dict "
            f"and plain config values. Original error: {str(e).splitlines()[0]}") from e


TRUST_ENV = "MODO_TRUST_CHECKPOINTS"


def _plain(x: Any) -> Any:
    """Numpy arrays and scalars to tensors and Python numbers, recursively, so ``weights_only=True`` can load them."""
    import numpy as np
    import torch

    if isinstance(x, np.ndarray):
        return torch.as_tensor(x)
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_plain(v) for v in x)
    return x


def save_checkpoint(obj: dict, path: str | Path) -> Path:
    """Save ``obj`` with numpy values turned into tensors and numbers, so :func:`safe_load` can read it."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_plain(obj), path)
    return path


def load_checkpoint(path: str | Path, map_location: str = "cpu", trust: bool = False) -> Any:
    """:func:`safe_load`; if the file needs more and the caller trusts it, unpickle it fully with a warning."""
    try:
        return safe_load(path, map_location)
    except RuntimeError:
        if not (trust or os.environ.get(TRUST_ENV) == "1"):
            raise RuntimeError(
                f"{Path(path)} is in an older checkpoint format that needs full unpickling, which can run code. "
                f"If you made it or trust its source, convert it once with 'python -m modo_sim.checkpoints convert "
                f"{path} NEW.pt', or set {TRUST_ENV}=1.") from None
        import torch

        warnings.warn(f"loading {Path(path)} with full unpickling because it is trusted; convert it with "
                      "'python -m modo_sim.checkpoints convert' to stop needing this", stacklevel=2)
        return torch.load(path, map_location=map_location, weights_only=False)


def load_resume_state(path: str | Path, map_location: str = "cpu") -> Any:
    """Read a training run's own resume file (optimiser and RNG states need full unpickling).

    Only for files the same training code wrote in the same output folder; never for a downloaded file.
    """
    import torch

    return torch.load(path, map_location=map_location, weights_only=False)


def convert(src: str | Path, dst: str | Path) -> Path:
    """Re-save a trusted checkpoint in the safe format (numpy values become tensors and numbers)."""
    obj = load_checkpoint(src, trust=True)
    out = save_checkpoint(obj, dst)
    safe_load(out)
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m modo_sim.checkpoints", description="Checkpoint tools.")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="re-save a trusted old checkpoint so it loads with weights_only=True")
    c.add_argument("src")
    c.add_argument("dst")
    a = p.parse_args(argv)
    print(convert(a.src, a.dst))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Old name, kept so that code written against it keeps working; new code calls load_resume_state.
trusted_resume_load = load_resume_state
