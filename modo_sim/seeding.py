# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""One place for seeds (issue #449). See "Seeding" in ``docs/reproduce.md``.

The rule for code in ``modo_sim/``, ``training/`` and ``benchmarks/``: every random draw comes from a generator
built from an explicit seed, never from hidden global state.

* NumPy: a ``numpy.random.Generator`` from :func:`numpy_rng` (or ``np.random.default_rng(seed)``, which is the
  same stream). Never ``np.random.seed`` or the legacy module functions (``np.random.rand``, ``np.random.choice``,
  ...), and never ``default_rng()`` without a seed.
* PyTorch: a ``torch.Generator`` from :func:`torch_generator` passed as ``generator=``, or, for a training loop
  that draws through PyTorch's global generator (weight initialisation, dropout), :func:`seed_everything` once
  at the start.
* Python's ``random`` module: not used by the package; :func:`seed_everything` seeds it for third-party code.
* MuJoCo: the simulator draws no random numbers itself. Randomness in the environments (start states, domain
  randomisation, occluders, camera shifts) comes from the Gymnasium ``reset(seed=...)`` generator.

``tests/test_seeding.py`` enforces the rule on the source tree and checks that the main commands rerun bit for
bit on CPU.
"""

from __future__ import annotations

import random
import sys
from typing import Any

import numpy as np

__all__ = ["numpy_rng", "seed_everything", "stream_seed", "torch_generator"]


def stream_seed(seed: int, *stream: int) -> int:
    """A 63-bit integer seed for an independent sub-stream of ``seed`` (``stream`` are integer labels).

    ``stream_seed(seed)`` with no labels is ``seed`` itself, so existing seeds keep their meaning. With labels
    the value comes from ``numpy.random.SeedSequence``, so ``stream_seed(7, 1)`` and ``stream_seed(7, 2)`` are
    unrelated rather than neighbours.
    """
    seed = _check(seed)
    if not stream:
        return seed
    return int(np.random.SeedSequence([seed, *(_check(s) for s in stream)]).generate_state(1, np.uint64)[0] >> 1)


def numpy_rng(seed: int, *stream: int) -> np.random.Generator:
    """``np.random.default_rng(seed)``, or ``np.random.default_rng([seed, *stream])`` with stream labels.

    Both forms are the generators the package already builds, so routing a call through here never changes
    its numbers.
    """
    seed = _check(seed)
    return np.random.default_rng([seed, *(_check(s) for s in stream)] if stream else seed)


def torch_generator(seed: int, *stream: int, device: Any = "cpu"):
    """A ``torch.Generator`` seeded with :func:`stream_seed` ``(seed, *stream)``, for ``generator=`` arguments."""
    import torch

    return torch.Generator(device=device).manual_seed(stream_seed(seed, *stream))


def seed_everything(seed: int) -> dict[str, bool]:
    """Seed the global generators of Python's ``random``, NumPy's legacy API and PyTorch (if installed).

    Code in this package does not draw from the first two; they are seeded for third-party libraries.
    ``torch.manual_seed(seed)`` gives the same PyTorch stream as calling it directly, so swapping one for the
    other does not change a training run. Returns which libraries were seeded.
    """
    seed = _check(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    seeded = {"random": True, "numpy": True, "torch": False}
    if "torch" in sys.modules or _has_torch():
        import torch

        torch.manual_seed(seed)
        seeded["torch"] = True
    return seeded


def _has_torch() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def _check(x: Any) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 0:
        raise ValueError(f"seeds must be non-negative integers, got {x!r}")
    return int(x)
