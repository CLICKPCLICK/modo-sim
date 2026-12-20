# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Script wrapper: the code lives in ``modo_sim.bench.fidelity`` (installed with ``pip install modo-sim``).

``python benchmarks/fidelity.py ...`` and ``import fidelity`` / ``import benchmarks.fidelity`` keep working.
"""

import sys

from modo_sim.bench import fidelity as _impl

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
