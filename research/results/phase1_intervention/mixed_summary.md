# Phase 1 Physical-Intervention Ranking (Primary: --track mixed)

- **Platform & run status:** **macOS arm64 development run** (`macOS-26.5.1-arm64`, Python `3.12.16`, MuJoCo `4.2.0`). Due to closed-loop chaos across platforms (e.g., `nominal__kit` all-policy Spearman `0.867` on macOS arm64 vs. `0.915` on Linux `research/results/push_t/fidelity_wm_kit_mixed_30seeds_p10_rate1_kaggle_run101a.json`, with per-seed physics coverage differing on 7 of 10 policies), these numbers are platform-specific. A **Linux (Kaggle CPU)** run added to `research/results/` after merge will serve as the canonical result set.
- **Track:** `mixed` (10 policies, 8 core; 30 dev start states `200000-200029`, horizon `150`, Protocol `1.0`)
- **Locked test split (`900000-999999`):** Completely untouched.
- **Undefined JSON metrics (`null` / `n/a`):** Rank/linear correlations are serialized as strict JSON `null` (`allow_nan=False`) whenever predicted or true scores have zero variance (e.g., `FrozenWorld`).
- **Calibration-only custom seeds (`100000-100009`):** Verified disjoint from dev and locked test via `seed_overlaps()`.
- **`exec_nominal` budget:** Fitted ONCE on nominal ModoPushT-v0 using the 20 calibration-only custom episodes (seeds 100000-100009 x {chase_eps0, chase_eps0.3} x 150 steps = 3,000 transitions) and kept strictly fixed across all four evaluated conditions.
- **`exec_sysid` budget (reported separately — adapted vs. non-adapted caveat):** Condition-specific known-condition adaptation reported separately from `exec_nominal`; re-fits only the scalar model parameters per condition using that condition's 20 calibration-only custom episodes (3,000 transitions) from `(read_pose(obs_rgb), converted_delta_action)`. Under `nominal`, `exec_sysid` and `exec_nominal` are identical. Because `kit` receives zero target-condition calibration episodes, comparing `exec_sysid` vs. `kit` under intervened conditions is an adapted (20 episodes/condition) vs. non-adapted (`kit` zero-shot) comparison; evaluating a `kit` model fine-tuned on the same 20 episodes per condition is deferred to a follow-up issue.

## Matched Physics References per Condition

| Condition | Env ID | Intervention Type | Matched MuJoCo Physics Reference |
|---|---|---|---|
| `nominal` | `ModoPushT-v0` | `none` | PhysicsOracle on nominal ModoPushT-v0 (default push_t.xml, ACTION_SCALE=0.02 m) |
| `slippery` | `ModoPushTShiftSlippery-v0` | `combined_frictionloss_and_damping` | PhysicsOracle on ModoPushTShiftSlippery-v0 (combined t_x, t_y, t_yaw frictionloss and damping x0.3) |
| `sticky` | `ModoPushTShiftSticky-v0` | `combined_frictionloss_and_damping` | PhysicsOracle on ModoPushTShiftSticky-v0 (combined t_x, t_y, t_yaw frictionloss and damping x3.0) |
| `action_gain_0p5` | `ModoPushTActionGain0p5-v0` | `control_mapping_action_gain` | Matched ActionGainPhysicsOracle on ModoPushTActionGain0p5-v0 (action_scale=ACTION_SCALE*0.5=0.01 m; receives nominal converted delta commands) |

## Ranking & Verdict Summary (`mixed` — macOS arm64 Development Run)

> **Verdict reporting note:** Under **`action_gain_0p5`**, physics passes only **1 of 300 episodes** (`0.3%` at the `0.95` coverage threshold), so Cohen's kappa (even `-0.004` for `oracle`) carries no information; **ranking fidelity only** is reported for `action_gain_0p5` (`n/a (1/300 pass)` / `—` in verdict columns). For the other conditions, physics pass rates are `13.0%` (`39/300`, `nominal`), `6.3%` (`19/300`, `slippery`), and `4.0%` (`12/300`, `sticky`), and 95% start-state cluster bootstrap confidence intervals (1,000 resamples) are shown directly next to kappa.

| Condition | Model | Physics Ref | Core Spearman | All Spearman | Core MMRV | Mean \|Gap\| | Verdict Kappa (95% CI) | False Pass | False Fail | Core Inversions |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal` (`39/300` pass) | `oracle` | `oracle_physics` | 0.881 | 0.939 | 0.016 | 0.017 | 0.419 [0.283, 0.577] | 0.054 | 0.564 | 1 |
| `nominal` (`39/300` pass) | `kit` | `oracle_physics` | 0.762 | 0.867 | 0.040 | 0.063 | 0.004 [-0.057, 0.107] | 0.023 | 0.974 | 4 |
| `nominal` (`39/300` pass) | `exec_nominal` | `oracle_physics` | 0.833 | 0.915 | 0.035 | 0.030 | 0.089 [-0.049, 0.246] | 0.057 | 0.872 | 2 |
| `nominal` (`39/300` pass) | `exec_sysid` | `oracle_physics` | 0.833 | 0.915 | 0.035 | 0.030 | 0.089 [-0.049, 0.246] | 0.057 | 0.872 | 2 |
| `nominal` (`39/300` pass) | `frozen` | `oracle_physics` | n/a | n/a | 0.136 | 0.545 | 0.000 [0.000, 0.000] | 0.000 | 1.000 | 25 |
| `slippery` (`19/300` pass) | `oracle` | `oracle_physics` | 0.786 | 0.891 | 0.027 | 0.033 | 0.626 [0.401, 0.788] | 0.021 | 0.368 | 4 |
| `slippery` (`19/300` pass) | `kit` | `oracle_physics` | -0.524 | 0.212 | 0.465 | 0.259 | -0.031 [-0.049, -0.012] | 0.021 | 1.000 | 17 |
| `slippery` (`19/300` pass) | `exec_nominal` | `oracle_physics` | -0.381 | 0.297 | 0.441 | 0.274 | 0.012 [-0.066, 0.150] | 0.043 | 0.947 | 15 |
| `slippery` (`19/300` pass) | `exec_sysid` | `oracle_physics` | 0.762 | 0.879 | 0.058 | 0.075 | 0.094 [0.000, 0.259] | 0.000 | 0.947 | 4 |
| `slippery` (`19/300` pass) | `frozen` | `oracle_physics` | n/a | n/a | 0.392 | 0.283 | 0.000 [0.000, 0.000] | 0.000 | 1.000 | 26 |
| `sticky` (`12/300` pass) | `oracle` | `oracle_physics` | 1.000 | 1.000 | 0.000 | 0.013 | 0.653 [0.427, 0.837] | 0.014 | 0.333 | 0 |
| `sticky` (`12/300` pass) | `kit` | `oracle_physics` | 0.167 | 0.564 | 0.231 | 0.120 | -0.030 [-0.045, -0.012] | 0.024 | 1.000 | 10 |
| `sticky` (`12/300` pass) | `exec_nominal` | `oracle_physics` | 0.214 | 0.600 | 0.229 | 0.129 | -0.042 [-0.060, -0.023] | 0.042 | 1.000 | 9 |
| `sticky` (`12/300` pass) | `exec_sysid` | `oracle_physics` | 0.786 | 0.891 | 0.027 | 0.037 | 0.201 [-0.026, 0.460] | 0.014 | 0.833 | 4 |
| `sticky` (`12/300` pass) | `frozen` | `oracle_physics` | n/a | n/a | 0.162 | 0.456 | 0.000 [0.000, 0.000] | 0.000 | 1.000 | 24 |
| `action_gain_0p5` (`1/300` pass; ranking only) | `oracle` | `oracle_physics_action_gain_0p5` | 0.929 | 0.964 | 0.032 | 0.018 | n/a (1/300 pass) | — | — | 2 |
| `action_gain_0p5` (`1/300` pass; ranking only) | `kit` | `oracle_physics_action_gain_0p5` | 0.095 | 0.345 | 0.343 | 0.260 | n/a (1/300 pass) | — | — | 12 |
| `action_gain_0p5` (`1/300` pass; ranking only) | `exec_nominal` | `oracle_physics_action_gain_0p5` | 0.167 | 0.370 | 0.394 | 0.315 | n/a (1/300 pass) | — | — | 10 |
| `action_gain_0p5` (`1/300` pass; ranking only) | `exec_sysid` | `oracle_physics_action_gain_0p5` | 0.976 | 0.988 | 0.004 | 0.018 | n/a (1/300 pass) | — | — | 0 |
| `action_gain_0p5` (`1/300` pass; ranking only) | `frozen` | `oracle_physics_action_gain_0p5` | n/a | n/a | 0.195 | 0.232 | n/a (1/300 pass) | — | — | 26 |
