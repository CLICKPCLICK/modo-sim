# Phase 1 Physical-Intervention Ranking (Primary: --track mixed)

- **Track:** `mixed` (10 policies, 8 core; 30 dev start states `200000-200029`, horizon `150`, Protocol `1.0`)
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

## Ranking & Verdict Summary (`mixed`)

| Condition | Model | Physics Ref | Core Spearman | All Spearman | Core MMRV | Mean |Gap| | Verdict Kappa | False Pass | False Fail | Core Inversions |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal` | `oracle` | `oracle_physics` | 0.881 | 0.939 | 0.016 | 0.017 | 0.419 | 0.054 | 0.564 | 1 |
| `nominal` | `kit` | `oracle_physics` | 0.762 | 0.867 | 0.040 | 0.063 | 0.004 | 0.023 | 0.974 | 4 |
| `nominal` | `exec_nominal` | `oracle_physics` | 0.833 | 0.915 | 0.035 | 0.030 | 0.089 | 0.057 | 0.872 | 2 |
| `nominal` | `exec_sysid` | `oracle_physics` | 0.833 | 0.915 | 0.035 | 0.030 | 0.089 | 0.057 | 0.872 | 2 |
| `nominal` | `frozen` | `oracle_physics` | n/a | n/a | 0.136 | 0.545 | 0.000 | 0.000 | 1.000 | 25 |
| `slippery` | `oracle` | `oracle_physics` | 0.786 | 0.891 | 0.027 | 0.033 | 0.626 | 0.021 | 0.368 | 4 |
| `slippery` | `kit` | `oracle_physics` | -0.524 | 0.212 | 0.465 | 0.259 | -0.031 | 0.021 | 1.000 | 17 |
| `slippery` | `exec_nominal` | `oracle_physics` | -0.381 | 0.297 | 0.441 | 0.274 | 0.012 | 0.043 | 0.947 | 15 |
| `slippery` | `exec_sysid` | `oracle_physics` | 0.762 | 0.879 | 0.058 | 0.075 | 0.094 | 0.000 | 0.947 | 4 |
| `slippery` | `frozen` | `oracle_physics` | n/a | n/a | 0.392 | 0.283 | 0.000 | 0.000 | 1.000 | 26 |
| `sticky` | `oracle` | `oracle_physics` | 1.000 | 1.000 | 0.000 | 0.013 | 0.653 | 0.014 | 0.333 | 0 |
| `sticky` | `kit` | `oracle_physics` | 0.167 | 0.564 | 0.231 | 0.120 | -0.030 | 0.024 | 1.000 | 10 |
| `sticky` | `exec_nominal` | `oracle_physics` | 0.214 | 0.600 | 0.229 | 0.129 | -0.042 | 0.042 | 1.000 | 9 |
| `sticky` | `exec_sysid` | `oracle_physics` | 0.786 | 0.891 | 0.027 | 0.037 | 0.201 | 0.014 | 0.833 | 4 |
| `sticky` | `frozen` | `oracle_physics` | n/a | n/a | 0.162 | 0.456 | 0.000 | 0.000 | 1.000 | 24 |
| `action_gain_0p5` | `oracle` | `oracle_physics_action_gain_0p5` | 0.929 | 0.964 | 0.032 | 0.018 | -0.004 | 0.007 | 1.000 | 2 |
| `action_gain_0p5` | `kit` | `oracle_physics_action_gain_0p5` | 0.095 | 0.345 | 0.343 | 0.260 | -0.006 | 0.020 | 1.000 | 12 |
| `action_gain_0p5` | `exec_nominal` | `oracle_physics_action_gain_0p5` | 0.167 | 0.370 | 0.394 | 0.315 | -0.006 | 0.097 | 1.000 | 10 |
| `action_gain_0p5` | `exec_sysid` | `oracle_physics_action_gain_0p5` | 0.976 | 0.988 | 0.004 | 0.018 | -0.003 | 0.003 | 1.000 | 0 |
| `action_gain_0p5` | `frozen` | `oracle_physics_action_gain_0p5` | n/a | n/a | 0.195 | 0.232 | 0.000 | 0.000 | 1.000 | 26 |
