# Phase 1 Separate Readout Ablation (--track mixed-state, NOT pooled with --track mixed)

- **Platform & run status:** **macOS arm64 development run** (`macOS-26.5.1-arm64`, Python `3.12.16`, MuJoCo `4.2.0`). Due to closed-loop chaos across platforms, these numbers are platform-specific; a **Linux (Kaggle CPU)** run added to `research/results/` after merge will serve as the canonical result set.
- **Track:** `mixed-state` (10 policies, 8 core; 30 dev start states `200000-200029`, horizon `150`, Protocol `1.0`)
- **Locked test split (`900000-999999`):** Completely untouched.
- **Undefined JSON metrics (`null` / `n/a`):** Rank/linear correlations are serialized as strict JSON `null` (`allow_nan=False`) whenever predicted or true scores have zero variance (e.g., `FrozenWorld`).
- **Calibration-only custom seeds (`100000-100009`):** Verified disjoint from dev and locked test via `seed_overlaps()`.
- **`exec_nominal` budget:** Fitted ONCE on nominal ModoPushT-v0 using the 20 calibration-only custom episodes (seeds 100000-100009 x {chase_eps0, chase_eps0.3} x 150 steps = 3,000 transitions) and kept strictly fixed across all four evaluated conditions.
- **`exec_sysid` budget (reported separately):** Condition-specific known-condition adaptation reported separately from `exec_nominal`; re-fits only the scalar model parameters per condition using that condition's 20 calibration-only custom episodes (3,000 transitions) from `(read_pose(obs_rgb), converted_delta_action)`. Under `nominal`, `exec_sysid` and `exec_nominal` are identical.

## Matched Physics References per Condition

| Condition | Env ID | Intervention Type | Matched MuJoCo Physics Reference |
|---|---|---|---|
| `nominal` | `ModoPushT-v0` | `none` | PhysicsOracle on nominal ModoPushT-v0 (default push_t.xml, ACTION_SCALE=0.02 m) |
| `slippery` | `ModoPushTShiftSlippery-v0` | `combined_frictionloss_and_damping` | PhysicsOracle on ModoPushTShiftSlippery-v0 (combined t_x, t_y, t_yaw frictionloss and damping x0.3) |
| `sticky` | `ModoPushTShiftSticky-v0` | `combined_frictionloss_and_damping` | PhysicsOracle on ModoPushTShiftSticky-v0 (combined t_x, t_y, t_yaw frictionloss and damping x3.0) |
| `action_gain_0p5` | `ModoPushTActionGain0p5-v0` | `control_mapping_action_gain` | Matched ActionGainPhysicsOracle on ModoPushTActionGain0p5-v0 (action_scale=ACTION_SCALE*0.5=0.01 m; receives nominal converted delta commands) |

## Ranking & Verdict Summary (`mixed-state` — macOS arm64 Development Run)

> **Verdict reporting note:** Under **`action_gain_0p5`**, physics passes only **1 of 300 episodes** (`0.3%` at the `0.95` coverage threshold), so Cohen's kappa carries no information; **ranking fidelity only** is reported for `action_gain_0p5` (`n/a (1/300 pass)` / `—` in verdict columns). For the other conditions, physics pass rates are `13.0%` (`39/300`, `nominal`), `6.3%` (`19/300`, `slippery`), and `4.0%` (`12/300`, `sticky`), and 95% start-state cluster bootstrap confidence intervals (1,000 resamples) are shown directly next to kappa.

| Condition | Model | Physics Ref | Core Spearman | All Spearman | Core MMRV | Mean \|Gap\| | Verdict Kappa (95% CI) | False Pass | False Fail | Core Inversions |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal` (`39/300` pass) | `exec_nominal+state_context` | `oracle_physics` | 0.905 | 0.952 | 0.017 | 0.021 | 0.096 [-0.067, 0.252] | 0.073 | 0.846 | 1 |
| `nominal` (`39/300` pass) | `exec_sysid+state_context` | `oracle_physics` | 0.905 | 0.952 | 0.017 | 0.021 | 0.096 [-0.067, 0.252] | 0.073 | 0.846 | 1 |
| `slippery` (`19/300` pass) | `exec_nominal+state_context` | `oracle_physics` | -0.524 | 0.224 | 0.465 | 0.277 | -0.011 [-0.080, 0.111] | 0.064 | 0.947 | 17 |
| `slippery` (`19/300` pass) | `exec_sysid+state_context` | `oracle_physics` | 0.714 | 0.855 | 0.037 | 0.081 | -0.018 [-0.032, 0.000] | 0.011 | 1.000 | 4 |
| `sticky` (`12/300` pass) | `exec_nominal+state_context` | `oracle_physics` | 0.238 | 0.612 | 0.229 | 0.134 | -0.052 [-0.072, -0.032] | 0.066 | 1.000 | 9 |
| `sticky` (`12/300` pass) | `exec_sysid+state_context` | `oracle_physics` | 0.690 | 0.842 | 0.055 | 0.045 | 0.133 [0.000, 0.336] | 0.003 | 0.917 | 5 |
| `action_gain_0p5` (`1/300` pass; ranking only) | `exec_nominal+state_context` | `oracle_physics_action_gain_0p5` | 0.167 | 0.370 | 0.394 | 0.316 | n/a (1/300 pass) | — | — | 10 |
| `action_gain_0p5` (`1/300` pass; ranking only) | `exec_sysid+state_context` | `oracle_physics_action_gain_0p5` | 0.976 | 0.988 | 0.004 | 0.018 | n/a (1/300 pass) | — | — | 0 |
