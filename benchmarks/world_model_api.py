# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Wrapper: the world-model API lives in ``modo_sim.bench.world_model_api``.

``from benchmarks.world_model_api import WorldModelAPI`` and ``import world_model_api`` keep working.
"""

import sys

from modo_sim.bench import world_model_api as _impl

sys.modules[__name__] = _impl
