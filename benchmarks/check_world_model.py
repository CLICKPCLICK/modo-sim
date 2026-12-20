# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Script wrapper: the code lives in ``modo_sim.bench.check`` (installed with ``pip install modo-sim``).

``python benchmarks/check_world_model.py ...`` and ``import check_world_model`` / ``import benchmarks.check_world_model`` keep working.
"""

import sys

from modo_sim.bench import check as _impl

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
