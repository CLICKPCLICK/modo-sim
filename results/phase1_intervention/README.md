# Phase 1: Controlled Physical-Intervention & Action-Swap Counterfactual Evaluation on ModoPushT-v0

**Author:** Junhao Chen (`@yisuanwang`), SIGS, Tsinghua University (`junhao-c24@mails.tsinghua.edu.cn`, https://yisuanwang.github.io/)  
**RFC & Maintainer Sign-Off:** https://github.com/CLICKPCLICK/modo-sim/discussions/564  
**MuJoCo Build:** `4.2.0` (canonical benchmark build) | **Protocol:** Fidelity Protocol `1.0` (`--velocity diff`) | **Locked Test Split (`900000–999999`):** Completely untouched.

---

## Protocol Guardrails & Maintainer Clarifications

1. **Zero Changes to Existing Benchmark Semantics:** Default `ModoPushT-v0`, `modo_sim/bench/shift.py`, Protocol `1.0`, `docs/api-surface.json`, existing tracks, locked test seeds (`900000–999999`), and leaderboard outputs are 100% untouched.
2. **Calibration-Only Custom Seeds (`100000–100009`):** Explicitly labeled as **calibration-only custom seeds** (distinct from Modo's dev range `200000–599999` and locked test range `900000–999999`), programmatically asserted disjoint via `seed_overlaps(range(100000, 100010)) == {"dev": [], "test": []}`.
3. **Nominal Baseline (`exec_nominal`) vs. Condition-Specific System ID (`exec_sysid`):**
   - `exec_nominal`: Fitted **once** on nominal `ModoPushT-v0` using 20 calibration episodes (`10` calibration-only custom seeds `100000–100009` × `2` scene-agnostic scripted policies `{chase_eps0, chase_eps0.3}` × `150` steps = `3,000` transitions), strictly via `(obs_rgb -> read_pose, converted_delta_action)` (`privileged = False`, zero MuJoCo state or XML access). Those fitted nominal parameters (`params_sha256: 31c85016...`) remain **strictly fixed** across all four conditions.
   - `exec_sysid`: Reported **separately**, using only its allocated 20 condition-specific calibration episodes (`3,000` transitions on calibration-only custom seeds `100000–100009` under that condition, strictly from `(obs_rgb -> read_pose, converted_delta_action)`).
4. **Explicit Matched MuJoCo Physics Reference per Condition:**
   - `nominal` (`ModoPushT-v0`): `PhysicsOracle` on nominal `push_t.xml` (`ACTION_SCALE = 0.02 m`).
   - `slippery` (`ModoPushTShiftSlippery-v0`): `PhysicsOracle` on shifted scene — **combined friction-loss and damping intervention** (`t_x`, `t_y`, `t_yaw` `frictionloss` & `damping` × `0.3`, not friction alone).
   - `sticky` (`ModoPushTShiftSticky-v0`): `PhysicsOracle` on shifted scene — **combined friction-loss and damping intervention** (`t_x`, `t_y`, `t_yaw` `frictionloss` & `damping` × `3.0`, not friction alone).
   - `action_gain_0p5` (`ModoPushTActionGain0p5-v0`, standalone opt-in module outside `shift.py`): matched **`ActionGainPhysicsOracle`** (`action_scale = ACTION_SCALE * 0.5 = 0.01 m`).
5. **Converted Delta-Action Interface Parity & GT-Cache Isolation:** Verified by unit tests in `tests/test_phase1_intervention.py` — policies emit normalized position actions converted into delta actions using nominal `ACTION_SCALE = 0.02`, both the environment and every `WorldModelAPI` receive that exact converted delta command, and both `ActionGainPushTEnv` and `ActionGainPhysicsOracle` apply the `0.5×` gain identically. GT caches are strictly isolated per condition and fail loudly on any mismatch.

---

## Primary Results: Policy Ranking & Verdicts (`--track mixed`, Image Context)

10 policies (8 core excluding `random`, `hold`), 30 fixed dev start states (`200000–200029`), horizon `150`, Protocol `1.0`. Every per-condition JSON under [`mixed/`](mixed/) passes `modo-eval verify` (`OK`).

| Condition | Model | Matched Physics Ref | Core Spearman | All Spearman | Core MMRV | Mean \|Gap\| | Verdict κ | False Pass | False Fail | Core Inversions |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nominal` | `oracle` | `oracle_physics` | 0.881 | 0.939 | 0.016 | 0.017 | 0.419 | 0.054 | 0.564 | 1 |
| `nominal` | `kit` | `oracle_physics` | 0.762 | 0.867 | 0.040 | 0.063 | 0.004 | 0.023 | 0.974 | 4 |
| `nominal` | `exec_nominal` | `oracle_physics` | 0.833 | 0.915 | 0.035 | 0.030 | 0.089 | 0.057 | 0.872 | 2 |
| `nominal` | `exec_sysid` | `oracle_physics` | 0.833 | 0.915 | 0.035 | 0.030 | 0.089 | 0.057 | 0.872 | 2 |
| `nominal` | `frozen` | `oracle_physics` | n/a | n/a | 0.136 | 0.545 | 0.000 | 0.000 | 1.000 | 25 |
| `slippery` | `oracle` | `oracle_physics` | 0.786 | 0.891 | 0.027 | 0.033 | 0.626 | 0.021 | 0.368 | 4 |
| `slippery` | `kit` | `oracle_physics` | -0.524 | 0.212 | 0.465 | 0.259 | -0.031 | 0.021 | 1.000 | 17 |
| `slippery` | `exec_nominal` | `oracle_physics` | -0.381 | 0.297 | 0.441 | 0.274 | 0.012 | 0.043 | 0.947 | 15 |
| `slippery` | `exec_sysid` | `oracle_physics` | **0.762** | **0.879** | **0.058** | **0.075** | 0.094 | 0.000 | 0.947 | **4** |
| `slippery` | `frozen` | `oracle_physics` | n/a | n/a | 0.392 | 0.283 | 0.000 | 0.000 | 1.000 | 26 |
| `sticky` | `oracle` | `oracle_physics` | 1.000 | 1.000 | 0.000 | 0.013 | 0.653 | 0.014 | 0.333 | 0 |
| `sticky` | `kit` | `oracle_physics` | 0.167 | 0.564 | 0.231 | 0.120 | -0.030 | 0.024 | 1.000 | 10 |
| `sticky` | `exec_nominal` | `oracle_physics` | 0.214 | 0.600 | 0.229 | 0.129 | -0.042 | 0.042 | 1.000 | 9 |
| `sticky` | `exec_sysid` | `oracle_physics` | **0.786** | **0.891** | **0.027** | **0.037** | **0.201** | 0.014 | 0.833 | **4** |
| `sticky` | `frozen` | `oracle_physics` | n/a | n/a | 0.162 | 0.456 | 0.000 | 0.000 | 1.000 | 24 |
| `action_gain_0p5` | `oracle` | `oracle_physics_action_gain_0p5` | 0.929 | 0.964 | 0.032 | 0.018 | -0.004 | 0.007 | 1.000 | 2 |
| `action_gain_0p5` | `kit` | `oracle_physics_action_gain_0p5` | 0.095 | 0.345 | 0.343 | 0.260 | -0.006 | 0.020 | 1.000 | 12 |
| `action_gain_0p5` | `exec_nominal` | `oracle_physics_action_gain_0p5` | 0.167 | 0.370 | 0.394 | 0.315 | -0.006 | 0.097 | 1.000 | 10 |
| `action_gain_0p5` | `exec_sysid` | `oracle_physics_action_gain_0p5` | **0.976** | **0.988** | **0.004** | **0.018** | -0.003 | 0.003 | 1.000 | **0** |
| `action_gain_0p5` | `frozen` | `oracle_physics_action_gain_0p5` | n/a | n/a | 0.195 | 0.232 | 0.000 | 0.000 | 1.000 | 26 |

---

## Cross-Policy Action-Swap Counterfactual Results

30 standard dev starting states (`200000–200029`), horizon `150`, replaying recorded converted delta-action sequences from 6 contrasting policy families (`dp_pusht_state_step90000`, `dp_pusht_state_step10000`, `expert_eps0`, `expert_eps0.5`, `random`, `hold`) from the identical Protocol 1.0 start context (mid-episode contact hand-over deferred to follow-up). Full data in [`action_swap_summary.json`](action_swap_summary.json).

| Condition | Model | Matched Physics Ref | Sensitivity (WM/GT) | Pose Div MAE (cm) | ΔCov MAE | Pair Sign Acc | Branch Spearman | Top-1 Hit | CF Regret |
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
| `sticky` | `exec_sysid` | `oracle_physics` | **1.028** | **3.94** | **0.241** | **0.807** | **0.705** | **0.467** | **0.088** |
| `sticky` | `frozen` | `oracle_physics` | 0.000 | 10.94 | 0.389 | 0.000 | n/a | 0.000 | 0.748 |
| `action_gain_0p5` | `oracle` | `oracle_physics_action_gain_0p5` | 1.000 | 0.00 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `action_gain_0p5` | `kit` | `oracle_physics_action_gain_0p5` | 0.900 | 7.28 | 0.304 | 0.416 | -0.128 | 0.033 | 0.470 |
| `action_gain_0p5` | `exec_nominal` | `oracle_physics_action_gain_0p5` | 0.830 | 7.78 | 0.304 | 0.385 | 0.041 | 0.133 | 0.369 |
| `action_gain_0p5` | `exec_sysid` | `oracle_physics_action_gain_0p5` | **0.995** | **2.45** | **0.119** | **0.865** | **0.781** | **0.633** | **0.098** |
| `action_gain_0p5` | `frozen` | `oracle_physics_action_gain_0p5` | 0.000 | 11.55 | 0.255 | 0.000 | n/a | 0.000 | 0.578 |

---

## Separate Readout Ablation (`--track mixed-state`, NOT Pooled with `--track mixed`)

See [`mixed_state_ablation_summary.md`](mixed_state_ablation_summary.md) and [`mixed_state_ablation/`](mixed_state_ablation/) for the separate `StateContext` ablation. Removing initial pose-readout error boosts `exec_nominal+state_context` on `nominal` (`Core Spearman 0.833 -> 0.905`, `Core MMRV 0.035 -> 0.017`), but does **not** rescue `exec_nominal` under dynamics interventions (`slippery`: `-0.524`, `sticky`: `0.238`, `action_gain_0p5`: `0.167`), confirming that zero-shot ranking collapse stems from dynamics mismatch rather than visual readout error.

---

## Artifact Layout & Reproduction

- `calibrated_params.json`: Fitted scalar physical parameters, Stage 1/2 diagnostics, and seed provenance (`100000–100009`).
- `provenance_manifest.json`: Source SHA-256 hashes, git commit, MuJoCo `4.2.0` / package versions, and CLI config.
- `mixed/`: 20 verified Fidelity Protocol `1.0` JSON results (`4 conditions × 5 models`).
- `mixed_state_ablation/`: 8 verified separate `--track mixed-state` JSON results.
- `mixed_summary.{json,md}`, `mixed_state_ablation_summary.{json,md}`, `action_swap_summary.{json,md}`.

```bash
# 1. Run unit tests (converted delta parity, GT-cache isolation, seed disjointness, API compliance)
pytest tests/test_phase1_intervention.py -v

# 2. Reproduce Phase 1 intervention ranking + separate mixed-state ablation
python benchmarks/phase1_intervention_ranking.py --out-dir results/phase1_intervention --seeds 30 --first-seed 200000 --horizon 150

# 3. Reproduce Phase 1 cross-policy action-swap counterfactual probe
python benchmarks/phase1_action_swap.py --out-dir results/phase1_intervention --seeds 30 --first-seed 200000 --horizon 150

# 4. Verify all Fidelity result JSONs
modo-eval verify results/phase1_intervention/mixed/*.json results/phase1_intervention/mixed_state_ablation/*.json
```
