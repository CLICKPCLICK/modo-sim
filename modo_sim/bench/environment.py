# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The software and hardware environment a result was produced in (issue #262).

``environment()`` returns a small JSON-safe dict that ``run_benchmark`` stores as ``summary["environment"]``:
the Python, NumPy, PyTorch, MuJoCo and Gymnasium versions, the operating system, the CPU model and, when CUDA is
available, the GPU name. Physics and network outputs can differ in the last digits between NumPy and MuJoCo builds
or between CPUs, so the full record makes differences across machines explainable. Every field falls back to
``None`` when it cannot be read; reading it never raises.
"""

from __future__ import annotations

import platform
import re
import subprocess
import sys
from pathlib import Path


def _version(module: str) -> str | None:
    """``module.__version__`` if the module can be imported, else None."""
    try:
        mod = __import__(module)
    except Exception:
        return None
    v = getattr(mod, "__version__", None)
    return None if v is None else str(v)


def cpu_model() -> str | None:
    """A readable CPU model name, or None when the system does not report one."""
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
                if re.match(r"\s*(model name|Hardware|Processor)\s*:", line):
                    name = line.split(":", 1)[1].strip()
                    if name:
                        return name
        elif sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=5).stdout.strip()
            if out:
                return out
    except Exception:
        pass
    return platform.processor() or platform.machine() or None


def gpu_name() -> str | None:
    """The name of the first CUDA device when PyTorch sees one, else None."""
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return None


def environment() -> dict:
    """The environment record stored in new result summaries (see the module docstring)."""
    return {
        "python": platform.python_version(),
        "numpy": _version("numpy"),
        "torch": _version("torch"),
        "mujoco": _version("mujoco"),
        "gymnasium": _version("gymnasium"),
        "os": platform.platform(),
        "machine": platform.machine() or None,
        "cpu": cpu_model(),
        "gpu": gpu_name(),
    }
