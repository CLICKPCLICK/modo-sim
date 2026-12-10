# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Print the EnvHub folder, for ``--env.hub_path="$(python -m modo_sim.integrations.lerobot)"``."""

from modo_sim.integrations.lerobot import envhub_path

if __name__ == "__main__":
    print(envhub_path())
