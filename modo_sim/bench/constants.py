# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Benchmark constants that need no PyTorch, so result checking (``modo-eval verify``) runs on a plain install."""

from __future__ import annotations

# the MuJoCo build the benchmark's ground truth is defined for (pinned in the bench extra of pyproject.toml)
BENCHMARK_MUJOCO = "4.2.0"

# protocol name -> (physics executes matched delta actions, policy kept in step at the hand-over)
# "1.0" (Fidelity Protocol 1.0, the default of the command-line tools) rolls out exactly as "v0.2"; its results
# also carry the core (anchor-free) metrics and protocol_version. "matched" is protocol v0.1, kept frozen as
# legacy so that stored results stay reproducible.
# "1.1" is a DRAFT (docs/benchmark/protocol-1.1.md, issue #250): the 1.0 rollouts with the policy's velocity channel
# fixed to the pusher's known position controller. It is opt-in and never the default until the draft is accepted.
PROTOCOLS = {"v0": (False, False), "matched": (True, False), "v0.2": (True, True), "1.0": (True, True),
             "1.1": (True, True)}
PROTOCOL_VERSION = {"v0": "0.0", "matched": "0.1-legacy", "v0.2": "0.2", "1.0": "1.0", "1.1": "1.1-draft"}
# the velocity channel a protocol fixes (protocols not listed leave it to --velocity, default "diff")
PROTOCOL_VELOCITY = {"1.1": "controller"}


def canonical_reasons(mujoco_version: str, protocol: str = "1.0", shift: str | None = None,
                      velocity: str = "diff") -> list[str]:
    """Why a run's numbers are not canonical, i.e. not comparable with the leaderboard (empty list: canonical).

    Canonical means the benchmark's pinned MuJoCo build, Protocol 1.0, unshifted physics and the default velocity
    channel (issue #379). Other settings are legitimate experiments; they are just not leaderboard numbers.
    """
    reasons = []
    if mujoco_version != BENCHMARK_MUJOCO:
        reasons.append(f"MuJoCo {mujoco_version} instead of the pinned {BENCHMARK_MUJOCO}")
    if protocol != "1.0":
        reasons.append(f"protocol {protocol} instead of 1.0")
    if shift:
        reasons.append(f"shifted physics ({shift})")
    if velocity != "diff":
        reasons.append(f"velocity channel '{velocity}' instead of 'diff'")
    return reasons
