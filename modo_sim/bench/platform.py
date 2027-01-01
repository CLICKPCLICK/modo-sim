# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Compute-platform metadata recorded in every new Fidelity result file (issue #641).

``collect_platform_info()`` returns a JSON-serializable dict with library versions
(Python, NumPy, PyTorch, MuJoCo, Gymnasium), CPU model/processor info, PyTorch CPU
instruction-set capability (``torch.backends.cpu.get_cpu_capability()``), OS metadata,
and logical CPU core count. Missing optional packages (such as ``torch``) or unavailable
hardware fields fall back to ``None`` rather than raising.
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any

_PROC_CPUINFO = Path("/proc/cpuinfo")

PLATFORM_KEYS: tuple[str, ...] = (
    "python",
    "numpy",
    "torch",
    "mujoco",
    "gymnasium",
    "os",
    "system",
    "release",
    "machine",
    "processor",
    "cpu_model",
    "cpu_count",
    "torch_cpu_capability",
)


def _package_version(module_name: str) -> str | None:
    """Return ``module.__version__`` if ``module_name`` can be imported, else ``None``."""
    try:
        mod = __import__(module_name)
    except Exception:
        return None
    version = getattr(mod, "__version__", None)
    return None if version is None else str(version)


def cpu_model() -> str | None:
    """Return a human-readable CPU model string, falling back to ``platform.processor()``."""
    try:
        if sys.platform.startswith("linux"):
            for line in _PROC_CPUINFO.read_text(encoding="utf-8", errors="replace").splitlines():
                if re.match(r"\s*(model name|Hardware|Processor)\s*:", line):
                    name = line.split(":", 1)[1].strip()
                    if name:
                        return name
        elif sys.platform == "darwin":
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or None


def torch_cpu_capability() -> str | None:
    """Return ``torch.backends.cpu.get_cpu_capability()`` if available, else ``None``."""
    try:
        import torch

        cpu_backend = getattr(getattr(torch, "backends", None), "cpu", None)
        get_cap = getattr(cpu_backend, "get_cpu_capability", None)
        if get_cap is None:
            return None
        capability = get_cap()
        return None if capability is None else str(capability)
    except Exception:
        return None


def collect_platform_info() -> dict[str, Any]:
    """Collect JSON-serializable compute-platform metadata for a benchmark result summary."""
    return {
        "python": platform.python_version(),
        "numpy": _package_version("numpy"),
        "torch": _package_version("torch"),
        "mujoco": _package_version("mujoco"),
        "gymnasium": _package_version("gymnasium"),
        "os": platform.platform() or None,
        "system": platform.system() or None,
        "release": platform.release() or None,
        "machine": platform.machine() or None,
        "processor": platform.processor() or None,
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "torch_cpu_capability": torch_cpu_capability(),
    }
