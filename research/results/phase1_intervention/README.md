# Phase 1: Controlled Physical-Intervention & Action-Swap Counterfactual Evaluation on ModoPushT-v0

- **Author:** Junhao Chen (`@yisuanwang`), SIGS, Tsinghua University (`junhao-c24@mails.tsinghua.edu.cn`, https://yisuanwang.github.io/)
- **RFC & Maintainer Sign-Off:** https://github.com/CLICKPCLICK/modo-sim/discussions/564
- **Platform & Run Status:** **macOS arm64 development run** (`macOS-26.5.1-arm64`, Python `3.12.16`, MuJoCo `4.2.0`) — see Platform Note below; **Linux (Kaggle CPU)** will serve as the canonical result set added to `research/results/` after merge.
- **Protocol:** Fidelity Protocol `1.0` (`--velocity diff`) | **Locked Test Split (`900000–999999`):** Completely untouched.

> **Platform Note (macOS arm64 Development Run vs. Canonical Linux Run):**
> All committed numeric artifacts in this directory were produced on **macOS arm64** (`macOS-26.5.1-arm64`, MuJoCo `4.2.0`, recorded in [`provenance_manifest.json`](provenance_manifest.json)) and are preserved intact with verified SHA-256 provenance. Because closed-loop Push-T rollouts are chaotic across floating-point/platform builds, per-seed trajectories differ from Linux: for example, comparing `nominal__kit` against the Linux reference run ([`research/results/push_t/fidelity_wm_kit_mixed_30seeds_p10_rate1_kaggle_run101a.json`](../push_t/fidelity_wm_kit_mixed_30seeds_p10_rate1_kaggle_run101a.json)), all-policy Spearman is `0.867` on macOS arm64 vs. `0.915` on Linux, with per-seed physics coverage differing on 7 of 10 policies. On the maintainer's Linux (Kaggle CPU) re-run of `nominal` (`mixed` pool, 30 dev seeds, Protocol `1.0`), all-policy Spearman is `0.976` (`oracle`), `0.915` (`kit`), and `0.988` (`exec_nominal` / `exec_sysid`). Treat the committed macOS artifacts here as a **development run**; the Linux (Kaggle CPU) suite added after merge will serve as the **canonical result set** under `research/results/`.

---

## Protocol Guardrails, Data-Collection Disclosure & Provenance

1. **Zero Changes to Existing Benchmark Semantics:** Default `ModoPushT-v0`, `modo_sim/bench/shift.py`, Protocol `1.0`, `docs/api-surface.json`, existing tracks, locked test seeds (`900000–999999`), and leaderboard outputs are 100% untouched.
2. **Calibration-Only Custom Seeds (`100000–100009`):** Explicitly labeled as **calibration-only custom seeds** (distinct from Modo's dev range `200000–599999` and locked test range `900000–999999`), programmatically asserted disjoint via `seed_overlaps(range(100000, 100010)) == {"dev": [], "test": []}`.
3. **Calibration Information-Channel Disclosure:**
   - **Trajectory collection policy (`obs["state"]`):** The scripted geometric exploration policies (`chase_eps0`, `chase_eps0.3`) read `obs["state"]` inside MuJoCo solely to collect contact-rich calibration rollouts (20 episodes = `10` seeds × `2` policies × `150` steps = `3,000` transitions per condition).
   - **Parameter fitter inputs (`privileged = False`):** `fit_physics_params()` receives **only** 6-D poses extracted from `128×128` RGB frames via `modo_sim.bench.pose_reader.read_pose(obs["rgb"])` and nominal converted delta actions (`ACTION_SCALE = 0.02`). Ground-truth MuJoCo state, XML parameters, and condition flags are never passed to the fitter or to `ExecutablePushTWorldModel`.
   - **Environment execution and evaluation:** Ground-truth MuJoCo state is used solely for physics simulation, exploration policy rollout collection, and benchmark coverage/verdict evaluation.
4. **Two-Stage Parameter Fitting & Calibration Fingerprint:**
   - **Stage 1 (`action_gain`):** Optimizes scalar `action_gain` via bounded 1-D search on 5-step free-space pusher windows while holding `pusher_kp = 9960.0` and `pusher_damping = 100.0` fixed to their nominal PD servo prior values (eliminating free-space `(kp / cp) * action_gain` collinearity).
   - **Stage 2 (effective fitted model parameters):** Holds Stage 1 pusher parameters fixed and jointly fits six effective tabletop/contact model parameters (`block_lin_friction`, `block_lin_damping`, `block_ang_friction`, `block_ang_damping`, `contact_mu`, `mass_ratio`; with `contact_compliance = 0.002` fixed) on 12-step contact-rich rollout windows via multi-start Nelder-Mead. Because these six parameters are jointly optimized for multi-step rollout accuracy, they are reported as **effective fitted model parameters**, not uniquely identified physical constants.
   - **Calibration cache integrity:** `calibrated_params.json` stores a deterministic `calibration_fingerprint` (`ba160af562dd...`) over Phase 1 source files, seeds, policies, horizon, priors, and package/MuJoCo versions, plus per-condition `params_sha256` digests; both `phase1_intervention_ranking.py` and `phase1_action_swap.py` validate the fingerprint and recompute every condition's `params_sha256`, refusing stale, missing, or modified calibration artifacts loudly.
5. **Nominal Baseline (`exec_nominal`) vs. Condition-Specific Adaptation (`exec_sysid`):**
   - `exec_nominal`: Fitted **once** on nominal `ModoPushT-v0` (20 episodes / 3,000 transitions on `100000–100009`) and kept **strictly fixed** (`params_sha256: 31c85016...`) across all four conditions.
   - `exec_sysid`: Reported **separately** as **condition-specific known-condition adaptation**, using only its allocated 20 calibration episodes under that known condition. Under `nominal`, `exec_sysid` and `exec_nominal` are identical by construction.
6. **Strict JSON Compliance (`allow_nan=False`):** Every JSON artifact under `research/results/phase1_intervention/` is serialized with `allow_nan=False`; standard JSON `null` denotes undefined ranking or linear correlation metrics (`spearman`, `pearson`, `kendall_tau_b`, etc.) when predicted or true scores have zero variance (e.g., `FrozenWorld`). All 28 Fidelity result JSONs pass `modo-eval verify` (`OK`).
7. **Matched MuJoCo Physics References & Interface Parity:**
   - `nominal` (`ModoPushT-v0`): `PhysicsOracle` (default `push_t.xml`, `ACTION_SCALE = 0.02 m`).
   - `slippery` (`ModoPushTShiftSlippery-v0`): `PhysicsOracle` — **combined friction-loss and damping intervention** (`t_x`, `t_y`, `t_yaw` `frictionloss` & `damping` × `0.3`, not friction alone).
   - `sticky` (`ModoPushTShiftSticky-v0`): `PhysicsOracle` — **combined friction-loss and damping intervention** (`t_x`, `t_y`, `t_yaw` `frictionloss` & `damping` × `3.0`, not friction alone).
   - `action_gain_0p5` (`ModoPushTActionGain0p5-v0`, opt-in outside `shift.py`): matched **`ActionGainPhysicsOracle`** (`action_scale = ACTION_SCALE * 0.5 = 0.01 m`). Policies emit normalized position actions converted to nominal delta actions (`ACTION_SCALE = 0.02`); both `ActionGainPushTEnv` and `WorldModelAPI` receive the exact same converted delta command, and `ActionGainPushTEnv` and `ActionGainPhysicsOracle` apply the `0.5×` gain identically.

---

## Independent Held-Out Calibration Validation & Parameter Stability (macOS arm64 Development Run)

To separate in-sample fitting diagnostics from out-of-sample generalization without touching dev (`200000–599999`) or locked test (`900000–999999`) seeds, we run 2-fold disjoint-seed validation strictly within the calibration-only custom seeds: Fold A fits on `100000–100004` (10 episodes) and evaluates on held-out `100005–100009` (10 episodes), and Fold B reverses the split (full details in [`calibrated_params.json`](calibrated_params.json)).

| Condition | Fit-Window 12-Step XY RMSE (cm) | **Held-Out 12-Step XY RMSE (cm)** | Fit-Window 12-Step Yaw RMSE (°) | **Held-Out 12-Step Yaw RMSE (°)** | Held-Out 5-Step Pusher RMSE (cm) | `action_gain` Cross-Fold Rel. Diff | Stage 2 Effective-Param Rel. Diff Range |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nominal` | 0.677 | **0.753** | 3.69 | **4.37** | 0.278 | **0.7%** (`0.994` vs `1.001`) | 5%–97% |
| `slippery` | 1.486 | **2.189** | 6.89 | **9.08** | 0.273 | **0.7%** (`0.994` vs `1.002`) | 43%–164% |
| `sticky` | 0.494 | **0.544** | 1.94 | **2.10** | 0.259 | **0.5%** (`0.994` vs `0.999`) | 1%–75% |
| `action_gain_0p5` | 0.325 | **0.338** | 1.41 | **1.42** | 0.150 | **0.9%** (`0.494` vs `0.498`) | 0.1%–54% |

- `action_gain` is stably identified across disjoint 5-seed folds (< 0.9% relative difference on all four conditions), and held-out 12-step rollout error remains close to fitting-window error on `nominal`, `sticky`, and `action_gain_0p5`.
- Stage 2 friction/damping/contact parameters show non-trivial cross-fold variation (especially dry friction vs. viscous damping trade-offs on `slippery`, where held-out XY error also widens from `1.49` to `2.19 cm`), confirming that Stage 2 parameters act as effective simulator parameters rather than uniquely identified physical constants.

---

## Primary Results: Policy Ranking & Verdicts (`--track mixed`, Image Context — macOS arm64 Development Run)

10 policies (8 core excluding `random`, `hold`), 30 fixed dev start states (`200000–200029`), horizon `150`, Protocol `1.0`. Every per-condition JSON under [`mixed/`](mixed/) is strict JSON (`allow_nan=False`) and passes `modo-eval verify` (`OK`).

> **Verdict Reporting Note (`action_gain_0p5` and 95% CIs):**
> - Under **`action_gain_0p5`**, physics passes only **1 of 300 episodes** (`0.3%` at the `0.95` coverage threshold), so Cohen's κ (even for `oracle`, `-0.004`) carries no information. **Ranking fidelity only** is reported for `action_gain_0p5` (verdict columns marked `n/a (1/300 pass)` / `—`).
> - For the other three conditions, physics pass rates are **`13.0%`** (`39/300`, `nominal`), **`6.3%`** (`19/300`, `slippery`), and **`4.0%`** (`12/300`, `sticky`); **95% start-state cluster bootstrap confidence intervals** (1,000 resamples from the verified JSON artifacts) are shown directly next to κ.

| Condition | Model | Matched Physics Ref | Core Spearman | All Spearman | Core MMRV | Mean \|Gap\| | Verdict κ (95% CI) | False Pass | False Fail | Core Inversions |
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

---

## Cross-Policy Action-Swap Counterfactual Results (macOS arm64 Development Run)

30 standard dev starting states (`200000–200029`), horizon `150`, open-loop replay of recorded converted delta-action sequences from **six policy instances across four policy categories** (2 Diffusion Policy checkpoints: `dp_pusht_state_step90000`, `dp_pusht_state_step10000`; 2 scripted-expert noise variants: `expert_eps0`, `expert_eps0.5`; `random`; `hold`). Shared handover context: `shared_context = 4` (`per_model_context`: `oracle=2`, `kit=4`, `exec_nominal=2`, `exec_sysid=2`, `frozen=2`; each model receives its trailing `wm.context` frames/actions so all models hand over at the exact same step). Full data in [`action_swap_summary.json`](action_swap_summary.json).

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
| `sticky` | `exec_sysid` | `oracle_physics` | 1.028 | 3.94 | 0.241 | 0.807 | 0.705 | 0.467 | 0.088 |
| `sticky` | `frozen` | `oracle_physics` | 0.000 | 10.94 | 0.389 | 0.000 | n/a | 0.000 | 0.748 |
| `action_gain_0p5` | `oracle` | `oracle_physics_action_gain_0p5` | 1.000 | 0.00 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `action_gain_0p5` | `kit` | `oracle_physics_action_gain_0p5` | 0.900 | 7.28 | 0.304 | 0.416 | -0.128 | 0.033 | 0.470 |
| `action_gain_0p5` | `exec_nominal` | `oracle_physics_action_gain_0p5` | 0.830 | 7.78 | 0.304 | 0.385 | 0.041 | 0.133 | 0.369 |
| `action_gain_0p5` | `exec_sysid` | `oracle_physics_action_gain_0p5` | 0.995 | 2.45 | 0.119 | 0.865 | 0.781 | 0.633 | 0.098 |
| `action_gain_0p5` | `frozen` | `oracle_physics_action_gain_0p5` | 0.000 | 11.55 | 0.255 | 0.000 | n/a | 0.000 | 0.578 |

**Empirical Takeaways (Scoped to Executable Physics Model vs. Neural World Model, with Adapted vs. Non-Adapted Caveat):**
- **Executable physics model vs. neural world model (unadapted / nominal):** On `nominal`, where neither model receives target-condition intervention data, the pure-NumPy executable physics model (`exec_nominal`) outperforms the zero-shot neural world model (`kit`) on policy ranking (`All Spearman 0.915` vs. `0.867` on macOS; `0.988` vs. `0.915` on Linux CPU) and open-loop action-swap branch ordering (`Branch Spearman 0.575` vs. `0.324`, `Pair Sign Acc 0.746` vs. `0.642` on macOS; `0.61` vs. `0.35` branch Spearman on Linux CPU). Under zero-shot physical interventions (`slippery`, `sticky`, `action_gain_0p5`), **both** unadapted nominal models (`kit` and fixed `exec_nominal`) suffer severe policy-ranking collapse.
- **Adapted (20 calibration episodes per condition) vs. non-adapted (`kit` zero-shot) caveat:** Because `exec_sysid` receives 20 condition-specific calibration episodes (`3,000` transitions) under each known condition while `kit` receives none, any comparison between `exec_sysid` and `kit` under intervened conditions compares an **adapted** model against a **non-adapted** zero-shot model, not a matched executable-vs-neural comparison. Evaluating a `kit` neural world model fine-tuned on the same 20 calibration episodes per condition as a matched adapted baseline is deferred to a follow-up issue.
- **Empirical effect of condition-specific calibration (no claim of improved intervention sensitivity):** Under `nominal`, `exec_sysid` and `exec_nominal` are identical by construction. Under `slippery`, condition-specific calibration does **not** improve open-loop action-swap counterfactual sensitivity or ordering: on the macOS development run, `exec_sysid` records branch Spearman `0.294` and pairwise sign accuracy `0.610` vs. `0.418` and `0.653` for fixed `exec_nominal` (and on the maintainer's Linux CPU re-run, `0.31` vs. `0.41` branch Spearman and `0.61` vs. `0.66` pair accuracy). Under `sticky` and `action_gain_0p5`, the adapted `exec_sysid` model shows higher ranking correlation and open-loop action-swap branch ordering than the unadapted models (`kit`, `exec_nominal`), while single-episode verdict reliability remains weak across all non-oracle models.

---

## Separate Readout Ablation (`--track mixed-state`, NOT Pooled with `--track mixed`)

See [`mixed_state_ablation_summary.md`](mixed_state_ablation_summary.md) and [`mixed_state_ablation/`](mixed_state_ablation/) for the separate `StateContext` ablation (macOS arm64 development run). Removing initial pose-readout error boosts `exec_nominal+state_context` on `nominal` (`Core Spearman 0.833 -> 0.905`, `Core MMRV 0.035 -> 0.017`), but does **not** rescue `exec_nominal` under dynamics interventions (`slippery`: `-0.524`, `sticky`: `0.238`, `action_gain_0p5`: `0.167`), confirming that zero-shot ranking collapse stems from dynamics mismatch rather than visual readout error.

---

## Scope & Methodological Limits

1. **Platform specificity (macOS arm64 development run):** Committed results here were generated on macOS arm64 (`MuJoCo 4.2.0`). Due to closed-loop chaos across platforms, Linux (Kaggle CPU) will be treated as the canonical result set added to `research/results/` after merge.
2. **Adapted vs. non-adapted comparison & follow-up baseline:** `exec_sysid` evaluates **condition-specific known-condition adaptation** using 20 calibration episodes per known condition (not autonomous detection of unknown physics changes), whereas `kit` is evaluated zero-shot without target-condition data. A matched baseline fine-tuning `kit` on the same 20 calibration episodes per condition is tracked as a follow-up issue.
3. **No general claim that calibration improves intervention sensitivity:** Under `nominal`, `exec_sysid` equals `exec_nominal`; under `slippery`, condition-specific calibration reduces open-loop action-swap branch Spearman and pairwise sign accuracy relative to fixed `exec_nominal` on both macOS and Linux. Results are reported neutrally as observed.
4. **In-sample fitting diagnostics vs. held-out validation:** The 12-step RMSE fields in `diagnostics` are in-sample fitting-window errors; out-of-sample generalization and cross-fold parameter coupling are reported separately in the 2-fold held-out calibration validation table above and in `calibrated_params.json`.
5. **Open-loop action-swap replay:** The Phase 1 action-swap probe replays recorded converted delta-action sequences open-loop from standard starting states; live mid-episode contact hand-over is explicitly deferred to a follow-up extension.
6. **Ranking fidelity vs. single-episode verdict reliability:** Policy ranking and episode-level pass/fail verdicts behave very differently and must be interpreted separately. Under `action_gain_0p5`, physics passes only `1/300` episodes (`0.3%`), so Cohen's κ carries no information and only ranking fidelity is reported. On `nominal` (`13.0%` pass), `slippery` (`6.3%` pass), and `sticky` (`4.0%` pass), single-episode verdict agreement remains weak across every non-oracle model (upper 95% CI bounds for κ remain well below Modo's `WEAK_KAPPA = 0.6` threshold, with false-fail rates of `0.833–1.000`). Consistent with Modo-Sim's core findings, these models can rank policies in some settings while remaining unsuitable for certifying individual episode pass/fail outcomes.
7. **Action-swap policy set:** The six action-swap trajectories come from six policy instances spanning four policy categories (two Diffusion Policy checkpoints, two scripted-expert noise variants, random, and hold), not six independent policy families.

---

## Artifact Layout & Reproduction

- `calibrated_params.json`: Effective fitted parameters, Stage 1/2 diagnostics, 2-fold held-out calibration validation & parameter stability, `calibration_fingerprint`, and 3-way data-collection disclosure.
- `provenance_manifest.json`: `base_git_commit` (upstream base commit), `source_snapshot_sha256`, per-file `source_file_sha256`, `calibration_fingerprint`, all 5 Diffusion Policy checkpoint SHA-256 hashes, Fidelity Kit `config.json` & `wm.pt` SHA-256 hashes, MuJoCo `4.2.0` / platform (`macOS-26.5.1-arm64`) / package versions, and SHA-256 hashes of all 32 result JSON artifacts.
- `mixed/`: 20 verified strict-JSON Fidelity Protocol `1.0` results (`4 conditions × 5 models`, macOS arm64 development run).
- `mixed_state_ablation/`: 8 verified strict-JSON separate `--track mixed-state` results (macOS arm64 development run).
- `mixed_summary.{json,md}`, `mixed_state_ablation_summary.{json,md}`, `action_swap_summary.{json,md}`.

```bash
# 1. Run Phase 1 unit tests (delta parity, GT-cache isolation, fingerprint & params_sha256 validation, strict JSON, subset runs)
pytest tests/test_phase1_intervention.py -v

# 2. Reproduce Phase 1 intervention ranking + separate mixed-state ablation
python benchmarks/phase1_intervention_ranking.py --out-dir research/results/phase1_intervention --seeds 30 --first-seed 200000 --horizon 150

# 3. Reproduce Phase 1 open-loop action-swap counterfactual probe
python benchmarks/phase1_action_swap.py --out-dir research/results/phase1_intervention --calibrated-params research/results/phase1_intervention/calibrated_params.json --seeds 30 --first-seed 200000 --horizon 150

# 4. Verify all 28 Fidelity result JSONs
modo-eval verify research/results/phase1_intervention/mixed/*.json research/results/phase1_intervention/mixed_state_ablation/*.json
```
