# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Safe checkpoint loading.

Every checkpoint Modo writes is a plain dict of tensors, numbers, strings, lists and dicts, so it loads with
``torch.load(..., weights_only=True)``, which refuses to run code stored in the file. A checkpoint that needs
arbitrary Python objects is refused with a clear message: a ``.pt`` file from someone else can execute code
when unpickled, so only convert files you trust (re-save them as ``{"state_dict": ..., "cfg": {...}}``).
"""

from __future__ import annotations

from pathlib import Path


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
