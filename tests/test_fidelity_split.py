# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""fidelity.py is split into policies.py and protocol.py; every old name still imports from fidelity (#98)."""

from modo_sim.bench import fidelity, policies, protocol

MOVED_TO_POLICIES = ["Policy", "DiffusionPolicyWrapper", "BCPolicyWrapper", "RandomPolicy", "HoldPolicy",
                     "ExpertPolicy", "HeldOutPolicy", "to_delta", "make_policy", "clone_policy", "POLICY_KINDS",
                     "STATEFUL_KINDS", "scripted_source_hash"]
MOVED_TO_PROTOCOL = ["GroundTruth", "run_ground_truth", "cached_ground_truth", "run_imagined", "run_imagined_batch",
                     "episode_target", "reset_policy", "coverage_of", "GOAL_ENVS", "PROTOCOLS", "PROTOCOL_VERSION",
                     "BENCHMARK_MUJOCO"]
STAYED = ["run_benchmark", "evaluate_policy", "bootstrap_ci", "main", "spearman", "mmrv", "core_metrics"]


def test_old_import_paths_are_the_same_objects():
    for name in MOVED_TO_POLICIES:
        assert getattr(fidelity, name) is getattr(policies, name), name
    for name in MOVED_TO_PROTOCOL:
        assert getattr(fidelity, name) is getattr(protocol, name), name
    for name in STAYED:
        assert hasattr(fidelity, name), name


def test_extra_policies_build_from_the_policies_module():
    from modo_sim.bench.extra_policies import ScheduledExpertPolicy

    assert issubclass(ScheduledExpertPolicy, policies.ExpertPolicy)
    assert isinstance(fidelity.make_policy(("sched", "late", 1.0)), policies.ExpertPolicy)
