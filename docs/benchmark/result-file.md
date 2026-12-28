# Read a Fidelity result file

Open the JSON written by `modo-eval --out`. Start with `summary` for the comparison across policies. Then inspect `policies`, the array of individual policy records, to see which policies account for a disagreement. Other experiments can have different file formats.

For example, these two fields come from the summary in
`research/results/push_t/fidelity_oracle_mixed_80seeds_p10_controller_velocity_kaggle_run91d.json`.

```json
{
  "world_model": "oracle_physics+controller_velocity",
  "env_id": "ModoPushT-v0"
}
```

This is a physics reference run with controller velocity on PushT. Check the task and velocity convention before comparing it with a learned model. The field guide below follows the current writer in `modo_sim/bench/fidelity.py`. Older files may omit fields. Missing values do not imply zero.

## Read it in Python

`modo_sim.results` loads a result file into typed, read-only objects and checks its protocol version. It needs
neither PyTorch nor MuJoCo.

```python
from modo_sim.results import load_result

r = load_result("research/results/push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json",
                protocols=("1.0",))           # refuse files of any other protocol version
s = r.summary
print(s.world_model, s.protocol_version, s.spearman, s.metric("core.mmrv"))
for p in r.policies:                          # one PolicyRecord per row of `policies`
    print(f"{p.name:30s} physics {p.gt_final_coverage:.3f}  imagined {p.wm_final_coverage:.3f}  gap {p.gap:+.3f}")
first = r.policy(r.policy_names[0])
for e in first.episodes()[:3]:               # per start state: e.start_state is first_seed + index
    print(e.start_state, e.gt_passed(s.success_coverage), e.wm_passed(s.success_coverage))
```

- `load_result` raises `ResultFormatError` (a `ValueError`) for a file that is not a push-task Fidelity result, and
  `ProtocolVersionError` for a protocol or `protocol_version` this release does not know, for the two fields
  disagreeing, or for a version outside `protocols`. Older files without `protocol_version` get the version their
  `protocol` maps to (`matched` is `0.1-legacy`).
- `iter_results(["research/results/push_t"], protocols=["1.0"])` walks folders and skips other files.
- Summary metrics missing from a file are `None`, never zero. `summary.metric("a.b")` reads any nested number, and
  every object keeps its JSON in `raw` for fields without an attribute.
- `summary.success_coverage` is the threshold stored with the verdicts, or the task's own threshold.

## What was run?

| Summary field | Meaning |
| --- | --- |
| `world_model`, `env_id` | Evaluator name including velocity suffix when applicable, and task identifier. |
| `protocol`, `protocol_version` | Rollout mode and its version description. The [protocol](protocol.md) determines how physics and imagination share initial observations and policy history. |
| `n_policies` | Number of policy rows including reference policies. |
| `seeds`, `first_seed`, `split` | Start-state count per policy, first seed recorded by the CLI and data split. Seed index i uses first_seed + i, starting at i = 0. |
| `horizon`, `start` | Rollout length in steps and optional offset into the trajectory. An omitted offset means the beginning. |
| `policy_xml`, `velocity_source` | Optional policy XML path and indication that the model supplies velocity when enabled. |
| `n_nonfinite_episodes` | Count of invalid pose rollouts scored as failures. The current writer omits this when none occur. |

## How closely did the rankings agree?

The following summary values use the full pool. See [metrics](metrics.md) for the formulas.

| Field | How to read it |
| --- | --- |
| `spearman`, `kendall_tau_b` | Correlation of ranks and tie-adjusted agreement of ordering. Higher is better. |
| `pearson` | Linear correlation of policy scores. A systematic offset can leave this high. |
| `mean_abs_gap` | Average absolute difference between physics and imagined policy means. Smaller is better. |
| `mmrv` | Mean maximum rank violation. A reversal between policies far apart in physics costs more. Smaller is better. |
| `pairwise_agreement`, `pairwise_agreement_tol0.02` | Fraction of correctly ordered pairs. The second skips pairs whose true scores differ by at most 0.02. |
| `metrics_version` | Scoring convention, including tie handling. |
| `core` | Recomputed ranking metrics after dropping trivial anchors. Check its own `n_policies` and `excluded` before comparing pools. |

### Optional analyses

- `ci95` contains bootstrap intervals for Spearman, MMRV and mean absolute gap. The resampling unit is the start state, shared across policies. Use `core.ci95` for the reduced pool.
- `bias` reports the paired test of imagined minus true coverage per policy with Holm adjustment. A positive difference means overestimation.
- `verdicts` compares episode pass/fail decisions. A false pass succeeds only in imagination. Check the deployed policy against the best physics policy and inspect deployment regret. `success_coverage` records a task-specific threshold when it differs from the default.
- `core.physics_episode_equivalent` compares the world model with physics on split samples. Read `pee` with `pee_lower_bound` before treating it as an exact crossing. Check `pee_ci95` and `crossing_probability` for uncertainty.
- `pool_difficulty` describes core score spread, near ties and the noisy physics reference. Closely spaced policies can be hard to order even when individual score errors are small.

## Inspect one policy

Find the row by `policy`. The `gt_` prefix denotes ground-truth physics and `wm_` denotes imagination.

| Row field | Meaning |
| --- | --- |
| `gt_final_coverage`, `wm_final_coverage` | Mean end-of-episode coverage over starts. These means drive the rankings. |
| `gt_max_coverage`, `wm_max_coverage` | Mean of each episode's peak coverage. A good peak with a poor final score suggests the policy lost coverage. |
| `gt_final_coverage_per_seed`, `wm_final_coverage_per_seed` | Aligned final scores. Compare the same index in both arrays before averaging. |
| `replay_t_err_cm@10/50/100` | Mean position error in centimetres when replaying actions at the indicated steps, using the last available sample for shorter replays. |
| `nonfinite_episodes` | Optional invalid episode count for this policy. |

## Reproduce a comparison

Check `command` for the invocation, `git_commit` for the code revision and `modo_version` for the installed release. Inspect `environment` for hardware and software, `torch_version` for PyTorch and `mujoco_version` for physics. If `mujoco_matches_benchmark` is false, small differences in contacts could change the outcome.

Compare `world_model_sha256` to identify checkpoint bytes. It can be null for a built-in evaluator or class. For Hub models, `world_model_hf_repo`, `world_model_hf_path` and `world_model_hf_revision` identify the repository, file and revision.
