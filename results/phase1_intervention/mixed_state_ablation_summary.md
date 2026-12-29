# Phase 1 Separate Readout Ablation (--track mixed-state, NOT pooled with --track mixed)

- **Track:** `mixed-state` (10 policies, 8 core; 30 dev start states `200000-200029`, horizon `150`, Protocol `1.0`)
- **Locked test split (`900000-999999`):** Completely untouched.
- **Undefined JSON metrics (`null` / `n/a`):** Rank/linear correlations are serialized as strict JSON `null` (`allow_nan=False`) whenever predicted or true scores have zero variance (e.g., `FrozenWorld`).
- **Calibration-only custom seeds (`100000-100009`):** Verified disjoint from dev and locked test via `seed_overlaps()`.
- **`exec_nominal` budget:** Fitted ONCE on nominal ModoPushT-v0 using the 20 calibration-only custom episodes (seeds 100000-100009 x {chase_eps0, chase_eps0.3} x 150 steps = 3,000 transitions) and kept strictly fixed across all four evaluated conditions.
- **`exec_sysid` budget (reported separately):** Condition-specific known-condition adaptation reported separately from exec_nominal; re-fits only the scalar model parameters per condition using that condition's 20 calibration-only custom episodes (3,000 transitions) from (read_pose(obs_rgb), converted_delta_action).

## Matched Physics References per Condition

| Condition | Env ID | Intervention Type | Matched MuJoCo Physics Reference |
|---|---|---|---|
| `nominal` | `ModoPushT-v0` | `none` | PhysicsOracle on nominal ModoPushT-v0 (default push_t.xml, ACTION_SCALE=0.02 m) |
| `slippery` | `ModoPushTShiftSlippery-v0` | `combined_frictionloss_and_damping` | PhysicsOracle on ModoPushTShiftSlippery-v0 (combined t_x, t_y, t_yaw frictionloss and damping x0.3) |
| `sticky` | `ModoPushTShiftSticky-v0` | `combined_frictionloss_and_damping` | PhysicsOracle on ModoPushTShiftSticky-v0 (combined t_x, t_y, t_yaw frictionloss and damping x3.0) |
| `action_gain_0p5` | `ModoPushTActionGain0p5-v0` | `control_mapping_action_gain` | Matched ActionGainPhysicsOracle on ModoPushTActionGain0p5-v0 (action_scale=ACTION_SCALE*0.5=0.01 m; receives nominal converted delta commands) |

## Ranking & Verdict Summary (`mixed-state`)

| Condition | Model | Physics Ref | Core Spearman | All Spearman | Core MMRV | Mean |Gap| | Verdict Kappa | False Pass | False Fail | Core Inversions |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal` | `exec_nominal+state_context` | `oracle_physics` | 0.905 | 0.952 | 0.017 | 0.021 | 0.096 | 0.073 | 0.846 | 1 |
| `nominal` | `exec_sysid+state_context` | `oracle_physics` | 0.905 | 0.952 | 0.017 | 0.021 | 0.096 | 0.073 | 0.846 | 1 |
| `slippery` | `exec_nominal+state_context` | `oracle_physics` | -0.524 | 0.224 | 0.465 | 0.277 | -0.011 | 0.064 | 0.947 | 17 |
| `slippery` | `exec_sysid+state_context` | `oracle_physics` | 0.714 | 0.855 | 0.037 | 0.081 | -0.018 | 0.011 | 1.000 | 4 |
| `sticky` | `exec_nominal+state_context` | `oracle_physics` | 0.238 | 0.612 | 0.229 | 0.134 | -0.052 | 0.066 | 1.000 | 9 |
| `sticky` | `exec_sysid+state_context` | `oracle_physics` | 0.690 | 0.842 | 0.055 | 0.045 | 0.133 | 0.003 | 0.917 | 5 |
| `action_gain_0p5` | `exec_nominal+state_context` | `oracle_physics_action_gain_0p5` | 0.167 | 0.370 | 0.394 | 0.316 | 0.077 | 0.074 | 0.000 | 10 |
| `action_gain_0p5` | `exec_sysid+state_context` | `oracle_physics_action_gain_0p5` | 0.976 | 0.988 | 0.004 | 0.018 | -0.004 | 0.007 | 1.000 | 0 |
