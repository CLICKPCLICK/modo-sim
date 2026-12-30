# Phase 1 Cross-Policy Action-Swap Counterfactual Evaluation

- **Platform & run status:** **macOS arm64 development run** (`macOS-26.5.1-arm64`, Python `3.12.16`, MuJoCo `4.2.0`). Due to closed-loop/numerical differences across platforms, these numbers are platform-specific; a **Linux (Kaggle CPU)** run added to `research/results/` after merge will serve as the canonical result set.
- **Start states:** 30 standard dev starting states (`200000-200029`), horizon `150`.
- **Shared handover context:** `shared_context = 4` frames (per-model context: `oracle=2`, `kit=4`, `exec_nominal=2`, `exec_sysid=2`, `frozen=2`; each model receives its trailing `wm.context` frames/actions so all models hand over at the exact same step).
- **Protocol scope:** Open-loop replay of recorded delta-action sequences from standard starting states (live mid-episode contact hand-over is explicitly deferred to a follow-up extension).
- **Swapped policies (6 policy instances across 4 policy categories — 2 Diffusion Policy checkpoints, 2 scripted-expert noise variants, random, hold):** `dp_pusht_state_step90000`, `dp_pusht_state_step10000`, `expert_eps0`, `expert_eps0.5`, `random`, `hold`.
- **Locked test split (`900000-999999`):** Completely untouched.
- **Claim scope & interpretation:** Under `nominal`, `exec_sysid` and `exec_nominal` are identical by construction, and comparing `exec_nominal` vs. `kit` reflects an executable physics model vs. neural world model comparison. Under `slippery`, condition-specific calibration does **not** improve action-swap sensitivity or branch ordering (`exec_sysid` branch Spearman `0.294` vs. `0.418` for `exec_nominal`, pair sign accuracy `0.610` vs. `0.653` on macOS; `0.31` vs. `0.41` and `0.61` vs. `0.66` on Linux CPU). Across intervened conditions, `exec_sysid` vs. `kit` compares an adapted model (20 calibration episodes per condition) against a non-adapted (`kit` zero-shot) model; a `kit` model fine-tuned on the same 20 episodes per condition is deferred to a follow-up issue.

| Condition | Model | Physics Ref | Sensitivity (WM/GT) | Pose Div MAE (cm) | ΔCov MAE | Pair Sign Acc | Branch Spearman | Top-1 Hit | CF Regret |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `nominal` | `oracle` | `oracle_physics` | 1.000 | 0.01 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `nominal` | `kit` | `oracle_physics` | 1.283 | 6.74 | 0.367 | 0.642 | 0.324 | 0.300 | 0.200 |
| `nominal` | `exec_nominal` | `oracle_physics` | 1.187 | 4.07 | 0.281 | 0.746 | 0.575 | 0.367 | 0.108 |
| `nominal` | `exec_sysid` | `oracle_physics` | 1.187 | 4.07 | 0.281 | 0.746 | 0.575 | 0.367 | 0.108 |
| `nominal` | `frozen` | `oracle_physics` | 0.000 | 11.20 | 0.435 | 0.000 | n/a | 0.000 | 0.827 |
| `slippery` | `oracle` | `oracle_physics` | 1.000 | 0.00 | 0.001 | 1.000 | 1.000 | 1.000 | 0.000 |
| `slippery` | `kit` | `oracle_physics` | 1.074 | 8.88 | 0.342 | 0.617 | 0.295 | 0.133 | 0.370 |
| `slippery` | `exec_nominal` | `oracle_physics` | 1.042 | 8.64 | 0.327 | 0.653 | 0.418 | 0.233 | 0.271 |
| `slippery` | `exec_sysid` | `oracle_physics` | 1.320 | 8.62 | 0.359 | 0.610 | 0.294 | 0.133 | 0.354 |
| `slippery` | `frozen` | `oracle_physics` | 0.000 | 13.70 | 0.357 | 0.000 | n/a | 0.000 | 0.758 |
| `sticky` | `oracle` | `oracle_physics` | 1.000 | 0.00 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `sticky` | `kit` | `oracle_physics` | 1.727 | 11.05 | 0.414 | 0.456 | -0.069 | 0.133 | 0.377 |
| `sticky` | `exec_nominal` | `oracle_physics` | 1.847 | 11.68 | 0.435 | 0.422 | -0.135 | 0.100 | 0.442 |
| `sticky` | `exec_sysid` | `oracle_physics` | 1.028 | 3.94 | 0.241 | 0.807 | 0.705 | 0.467 | 0.088 |
| `sticky` | `frozen` | `oracle_physics` | 0.000 | 10.94 | 0.389 | 0.000 | n/a | 0.000 | 0.748 |
| `action_gain_0p5` | `oracle` | `oracle_physics_action_gain_0p5` | 1.000 | 0.00 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `action_gain_0p5` | `kit` | `oracle_physics_action_gain_0p5` | 0.900 | 7.28 | 0.304 | 0.416 | -0.128 | 0.033 | 0.470 |
| `action_gain_0p5` | `exec_nominal` | `oracle_physics_action_gain_0p5` | 0.830 | 7.78 | 0.304 | 0.385 | 0.041 | 0.133 | 0.369 |
| `action_gain_0p5` | `exec_sysid` | `oracle_physics_action_gain_0p5` | 0.995 | 2.45 | 0.119 | 0.865 | 0.781 | 0.633 | 0.098 |
| `action_gain_0p5` | `frozen` | `oracle_physics_action_gain_0p5` | 0.000 | 11.55 | 0.255 | 0.000 | n/a | 0.000 | 0.578 |
