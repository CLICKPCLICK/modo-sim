# Modo (`modo-sim`)

[![Tests](https://github.com/CLICKPCLICK/modo-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/CLICKPCLICK/modo-sim/actions/workflows/tests.yml) [![codecov](https://codecov.io/gh/CLICKPCLICK/modo-sim/graph/badge.svg)](https://codecov.io/gh/CLICKPCLICK/modo-sim) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24980992.svg)](https://doi.org/10.5281/zenodo.24980992) [![Demo on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-world%20model%20vs%20physics-yellow)](https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/notebooks/colab_quickstart.ipynb)

**Modo** is an open-source hybrid neuro-physical simulator for reinforcement learning and embodied-AI research. You bring the model; Modo provides the world through a standard Gymnasium API.

**Try it in the browser:** the [demo Space](https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics) runs the same policy in real MuJoCo and inside Modo World Model v0, side by side, for four policies and six start seeds (source and the interactive version: [`demo_space/`](demo_space/)).

Created and maintained by **Priyanshu Yadav** ([@CLICKPCLICK](https://github.com/CLICKPCLICK)).

![A scripted expert solving ModoPushT-v0](https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/demo_rollout.gif)

Modo ships three tasks: **ModoPushT-v0**, push a T-shaped block onto a target pose with a planar pusher in MuJoCo; **ModoPushL-v0**, the same with an L-shaped block (see [Second task](#second-task-modopushl-v0)); and **ModoPushTPosts-v0**, Push-T with four fixed posts that the block slides and pivots against (see [Third task](#third-task-modopushtposts-v0)). To try it in the browser, open the [Colab quickstart](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/notebooks/colab_quickstart.ipynb): it runs the expert, loads a dataset episode and runs a small Fidelity Benchmark in about 10 minutes. It runs on a laptop CPU and has clean hooks for the parts that come next: a 3D Gaussian Splatting renderer, a learned world model, and remote rollouts.

## Status (v0.6.0)

| What | Result |
| --- | --- |
| Tasks | `ModoPushT-v0`, `ModoPushL-v0` and `ModoPushTPosts-v0`, same API, actions, state and success rule |
| Gymnasium compliance | `check_env` passes in `rgb_state` and `state` modes for all three tasks; 38 tests pass |
| Speed (one CPU core, Linux) | about 5,700 steps/s headless (state only); about 60 steps/s with 128 x 128 RGB; `make_vec` runs copies in parallel |
| Scripted expert (`PushTExpert`) | reaches 95% target coverage on 49 of 50 seeds (98%) within 300 steps; median 151 steps |
| Dataset generator | random-interaction and expert episodes; about 1.4 MB and 3.5 s of CPU time per 200-step episode |
| Behaviour cloning baseline | 30 to 34% success on unseen seeds from 1,000 expert demos (see Baselines) |
| Diffusion Policy baseline | 92% success, 0.95 final coverage on 100 unseen seeds (free Kaggle T4, 100k steps; see Baselines) |
| World Model v0 | 1.9 cm T-block error 1 s ahead (GPU model); ranks 12 close GPU policies about as well as exact physics (Spearman 0.79 ± 0.06 over 3 training seeds vs 0.80, 50 seeds), but scores good policies about 0.06 coverage too low |
| Phase 2 gate | a Diffusion Policy trained only on demos imagined in the world model succeeds on 81% of unseen MuJoCo seeds, vs 86% for the same recipe on real demos (see [Phase 2 gate](#phase-2-gate-a-policy-trained-inside-the-world-model-tested-in-mujoco-kaggle-run-36)) |
| Fidelity Benchmark, 10-policy mixed pool (Push-T) | best learned world model: Spearman 0.98 ± 0.01, MMRV 0.010 ± 0.005 against MuJoCo (large dynamics network, 20% expert data, three seeds); ranking peaks at about 40% expert data and drops again at 60 to 80% (see [How much expert data?](#how-much-expert-data-kaggle-runs-9-10-16-and-23)) |
| PPO (Stable-Baselines3), 100k steps | runs with no Modo-specific code; final distance 0.129 m vs 0.131 m for random actions (not learned at this budget) |

Numbers come from `examples/demo_rollout.py --eval 50` and `examples/train_ppo.py`. Speeds will differ on other machines.

## Install

```bash
pip install modo-sim               # from PyPI; add "modo-sim[train]" for the training examples
```

From source (for development):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"            # add ",train" for the PPO example
pytest
```

## Use

```python
import gymnasium as gym
import modo_sim  # registers "ModoPushT-v0"

env = gym.make("ModoPushT-v0", obs_mode="state")      # or "rgb_state" for 128x128 images
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["coverage"], info["iou"], info["is_success"])
env.close()
```

Run the demo (FPS benchmark, GIF of a solved episode, expert success rate):

```bash
python examples/demo_rollout.py --eval 20
```

Train PPO with an off-the-shelf library:

```bash
pip install -e ".[train]"
python examples/train_ppo.py --timesteps 100000
```

## Baselines

Behaviour cloning (`examples/train_bc.py`): a 3-layer MLP (512 units) learns state to action from the 1,000 expert demonstrations on Hugging Face (`pusht_expert`, 958 successful episodes, 90/10 train/validation split), then is tested on 50 seeds that are not in the dataset (100000 to 100049).

| Policy | Success (95% coverage) | Mean final coverage |
| --- | --- | --- |
| `PushTExpert` (privileged planner) | 98% | n/a |
| BC, 250 epochs | 34% | 0.81 |
| BC, 120 epochs | 30% | 0.82 |
| BC, 40 epochs | 14% | 0.68 |
| BC with action chunking (predict 4, execute 1), 60 epochs | 16% | 0.67 |
| BC with action chunking (predict 8, execute 4), 40 epochs | 6% | 0.66 |

The simple MLP gets the block close to the target but rarely finishes the last precise adjustments. Longer training helps until the model starts to overfit (validation loss rises after about 120 epochs). Action chunking hurts here: the expert takes different actions in the same state depending on its plan, and a mean-squared-error model averages them. Policies that model several possible actions, such as Diffusion Policy, are the natural next baseline. With 50 test seeds, each result has an uncertainty of roughly plus or minus 6 points.

```bash
pip install -e ".[train]"
hf download clickpclick/modo-pusht --repo-type dataset --include "pusht_expert/*" --local-dir data
python examples/train_bc.py --data data/pusht_expert --epochs 120
```

### Diffusion Policy

`examples/train_diffusion.py` is a compact, dependency-free re-implementation of the CNN Diffusion Policy (Chi et al., 2023) with the paper's Push-T settings: observation horizon 2, 16 predicted actions, 8 executed, 100 DDPM steps for training and 16 DDIM steps at test time, EMA weights. It uses **position actions** (`ModoPushT-v0(action_mode="position")`), which the paper found far better than velocity control; the expert's delta actions are converted exactly with `MujocoBackend.delta_to_position`, and the network predicts targets relative to the current pusher position.

| Policy (unseen seeds) | Success (coverage at least 0.95) | Final coverage | Max coverage |
| --- | --- | --- | --- |
| Expert (scripted planner), 50 seeds | 98% | | |
| **Diffusion Policy**, U-Net 128/256/512, 100k steps, Kaggle T4 (4.3 h), 100 seeds | **92%** | **0.95** | **0.96** |
| Diffusion Policy, 4.5M params, 30k steps, 2-core CPU (2.5 h), 50 seeds | 48% | 0.93 | 0.95 |
| Behaviour cloning MLP, 250 epochs | 34% | 0.81 | |

The GPU model is the paper-size network (U-Net widths 128/256/512, batch 256) trained for 100k steps with `notebooks/kaggle_full_pipeline.ipynb` on one free Kaggle T4; it nearly closes the gap to the privileged scripted expert. The CPU model (widths 64/128/256, batch 128, 30k steps) shows what a laptop-class machine reaches. The paper reports 0.95 maximum coverage for state-based Diffusion Policy on its own 2-D Push-T with 200 human demos; the tasks differ, so treat that as a sanity check, not a benchmark comparison.

```bash
python examples/train_diffusion.py --data data/pusht_expert --steps 100000 --ckpt-every 10000
python examples/train_diffusion.py --eval-ckpts dp_pusht_state_step*.pt --eval-episodes 100
```

## World Model v0 (Phase 2, first version)

`modo_sim/neural/world_model.py` is a small action-conditioned latent world model: a 64x64 convolutional autoencoder (16x8x8 latents), a **state probe** that reads the pusher and T-block pose out of a latent, and a FiLM-conditioned latent dynamics network trained with noise on the context latents (as in the 2026 Interactive World Simulator paper) and 4-step unrolling. Because MuJoCo knows the exact state behind every frame, Modo scores imagined rollouts in physical units, not only pixels. `examples/train_world_model.py` trains and evaluates it.

Open-loop prediction on held-out episodes. The GPU model was trained on a free Kaggle T4 (2,000 `pusht_random` episodes, autoencoder width 64, 2.4M + 1.4M parameters, about 90 minutes, 50 held-out episodes); the CPU model on a 2-core CPU (300 episodes, width 32, 0.6M + 1.4M parameters, about 1.7 hours, 20 held-out episodes, 128 windows):

| Steps ahead (50 steps = 1 s) | 1 | 5 | 10 | 25 | 50 |
| --- | --- | --- | --- | --- | --- |
| T-block position error, cm, **GPU model** | **0.13** | **0.24** | **0.38** | **0.82** | **1.88** |
| T-block position error, cm, CPU model | 0.35 | 0.52 | 0.78 | 1.51 | 2.65 |
| "nothing moves" baseline, cm (CPU held-out set) | 0.17 | 0.76 | 1.51 | 3.52 | 6.15 |
| T-block yaw error, degrees, **GPU** / CPU | **0.4** / 1.2 | **0.8** / 2.1 | **1.6** / 3.7 | **4.1** / 8.6 | **8.5** / 17.1 |
| Pusher position error, cm, **GPU** / CPU | **0.18** / 0.68 | **0.27** / 0.71 | **0.44** / 1.01 | **0.93** / 1.68 | **1.85** / 2.92 |
| PSNR, dB, **GPU** / CPU | **41.9** / 32.2 | **37.5** / 30.2 | **34.5** / 28.6 | **30.5** / 25.8 | **26.9** / 24.2 |

More data and a wider autoencoder roughly halve every error; the GPU model also beats the "nothing moves" baseline at a single step, which the CPU model did not. Its probe reads the T-block from a real frame's latent with 0.16 cm error, and its action-shuffle ratio (below) is 10.2. CPU-model notes: it beats the "nothing moves" baseline from 5 steps on; at 1 step it is worse because the probe itself has about 0.5 cm error. The **action-shuffle test** (Hansen and Wang, 2026; error with another episode's actions divided by error with the true actions, first 10 steps) is 4.5, so the model clearly uses the actions. The CPU model's imagined frames blur after about 25 steps; the GPU model's do not (see the diffusion decoder result below). `results/world_model_v0_rollouts.gif` shows ground truth (top) against imagination (bottom).

### Phase 2 gate: a policy trained inside the world model, tested in MuJoCo (Kaggle run 36)

The scripted expert collects 500 Push-T demonstrations (seeds 0 to 499) **inside a learned world model**: the first frames come from MuJoCo, then every state comes from the world model (`examples/imagined_demos.py`). A state Diffusion Policy is trained on the episodes the world model counts as solved and then run in **real MuJoCo** on 100 unseen seeds. The baseline is the same recipe trained on real expert demonstrations from the same 500 seeds.

| Policy trained on | Training episodes | Success in MuJoCo (100 unseen seeds) | Mean final coverage |
| --- | --- | --- | --- |
| Real expert demos (baseline) | 478 | **86%** | 0.96 |
| Imagined demos, large world model (256-wide dynamics, 20% expert data) | 497 | **81%** | 0.94 |
| Imagined demos, kit world model (random data) | 295 | 61% | 0.92 |

**The gate is passed with the larger world model:** a policy that never saw a MuJoCo state during training succeeds on 81% of unseen seeds, 5 points below the policy trained on real demos. With one training run per policy and 100 evaluation episodes (standard error about 4 points), the two are close; the random-data kit model gives a clearly weaker policy, partly because the expert solves only 59% of its episodes inside it, so it yields fewer demos.

Two caveats. First, the actions in the imagined demos come from the scripted expert, which plans on its own MuJoCo copy synced to each imagined state; the policy never sees physics, but its teacher does, so this tests whether imagined *states* are good enough to learn from, not whether a policy can be found without physics. Second, imagined trajectories drift: replaying the imagined action sequences open-loop in MuJoCo succeeds in only 0.2% (kit) and 3.6% (large model) of episodes, even though the closed-loop policies trained on them work. File: `results/phase2_policy_in_world_model.json`.

## Fidelity Benchmark (Phase 3)

`benchmarks/fidelity.py` asks: **does a world model rank policies the way physics does?** Every policy runs from the same start states once in MuJoCo and once closed-loop inside the world model (state-based policies observe the probed state), both scored by T-block coverage after 150 steps.

### How to read Spearman and MMRV

**Spearman** compares the two rankings. Higher is better, and **1.0** means the world model puts every policy in the same order as MuJoCo.

**MMRV** (mean maximum rank violation, as in SIMPLER) measures how much the mistakes matter. For each pair the model gets backwards, look at the gap in MuJoCo coverage. Take the largest such gap for each policy (zero if none), then average over all policies. Lower is better, and **0** means no pairs are out of order.

This example uses **made-up coverage scores** for three policies.

| Policy | MuJoCo | World model |
| --- | ---: | ---: |
| A | 0.90 | 0.90 |
| B | 0.80 | 0.78 |
| C | 0.79 | 0.81 |

The model swaps B and C, so **Spearman drops to 0.5**. But B and C are only 0.01 apart in MuJoCo. Each contributes 0.01 and A contributes zero, so **MMRV stays small** at (0 + 0.01 + 0.01) / 3 ≈ **0.0067**.

### Benchmark v0

We evaluated 10 Diffusion Policy checkpoints (3k to 30k steps) plus "random" and "hold" references, with 20 seeds each. **The tables in this section use the v0 protocol, which v0.1 below corrects.**

| Metric | World Model v0 (CPU) |
| --- | --- |
| Spearman rank correlation | 0.92 |
| Pearson correlation | 0.99 |
| Mean absolute gap in coverage | 0.12 |
| MMRV (lower is better) | 0.029 |

The world model orders the policies almost exactly as MuJoCo does but under-rates the good ones (about 0.55 imagined vs 0.71 true coverage for the final checkpoints). Replaying each policy's true actions open-loop gives larger T-block errors for the Diffusion Policy checkpoints (7 to 15 cm after 100 steps) than for the random-like references (3 to 4 cm), which is consistent with Hansen and Wang (2026): a world model trained only on random interaction is least reliable in the states that good policies visit. Full numbers: `results/fidelity_v0_cpu.json`.

**Data-coverage experiment.** To test that explanation, the same world model was retrained (same autoencoder, same dynamics budget) with 100 expert episodes (about 20% of frames) added to the 300 random ones. Evaluated on the same policies and seeds:

| | Random data only | Random + 20% expert |
| --- | --- | --- |
| Diffusion Policy replay error after 50 / 100 steps, cm | 5.7 / 9.8 | **4.3 / 7.5** |
| Mean absolute coverage gap | 0.118 | **0.065** |
| Spearman / Pearson | 0.92 / 0.99 | 0.91 / 0.97 |
| MMRV | 0.029 | 0.045 |
| Held-out random episodes, T-block error 50 steps ahead | 2.65 cm | 2.94 cm |

Covering the states good policies visit cut the world model's error there by about a quarter and halved its scoring bias, at a small cost on random-interaction states; the ranking stayed about the same. This is a single training run with 20 seeds per policy, so small differences (for example in MMRV) are within noise. Files: `results/fidelity_v0_cpu_mixed_data.json`, `results/world_model_v0_cpu_mixed_data_eval.json`.

```bash
python examples/train_world_model.py --data data/pusht_random --episodes 3000
python benchmarks/fidelity.py --world-model runs/world_model/wm.pt --policies dp_pusht_state_step*.pt --seeds 50
```

### Benchmark v0.1: matched actions, bounds and repeat runs

Checking the benchmark against a **physics oracle** (MuJoCo itself started from the true state, `--world-model oracle`) exposed a flaw in v0: MuJoCo executed the Diffusion Policy's raw position targets, but about a fifth of those targets are more than 2 cm away and cannot be expressed as one world-model action (1.0 = 2 cm per 20 ms step). Physics and imagination therefore executed different commands, which inflated every world model's error, the oracle's included. In **v0.1** (now the default, `--protocol matched`) MuJoCo executes exactly the delta commands the world model receives, and the oracle replays every policy with zero error. The v0 numbers above are kept for the record.

Same 12 policies and 20 seeds; world models retrained with three dynamics seeds (same autoencoder), mean ± standard deviation:

| Metric | Random data (n=3) | Random + 20% expert (n=3) | Physics oracle (upper bound) | Frozen world (lower bound) |
| --- | --- | --- | --- | --- |
| Spearman | 0.87 ± 0.01 | 0.88 ± 0.02 | 0.94 | -0.38 |
| Pearson | 0.97 ± 0.00 | 0.96 ± 0.01 | 0.99 | n/a (constant) |
| Mean absolute coverage gap | 0.125 ± 0.032 | **0.080 ± 0.012** | 0.033 | 0.397 |
| MMRV (lower is better) | 0.064 ± 0.009 | 0.071 ± 0.007 | 0.036 | 0.304 |
| Diffusion Policy replay error, 50 steps, cm | 4.5 ± 0.2 | **3.5 ± 0.3** | 0.0 | 10.1 |
| Diffusion Policy replay error, 100 steps, cm | 8.1 ± 0.1 | **6.4 ± 0.7** | 0.0 | 12.7 |

Three findings. (1) **The benchmark has a ceiling below 1.** Even exact physics reaches only Spearman 0.94 and MMRV 0.036 closed-loop: policies inside a world model observe velocities estimated from consecutive poses, and Push-T contact amplifies those small differences. Scores should be read against the oracle, and close policies need more than 20 seeds to separate. (2) **The data-coverage effect holds across seeds**: adding 20% expert data cuts replay error on policy-visited states by about a fifth to a quarter and the scoring bias by about a third, well outside the seed-to-seed spread. (3) It does **not** improve ranking; MMRV is slightly worse with expert data, though within about one standard deviation. Files: `results/fidelity_v01_cpu_*.json`, `results/fidelity_v01_cpu_summary.json`; table generated by `scripts/summarize_fidelity.py`.

### GPU scale (Kaggle runs 1, 2 and 5, v0.1 protocol, 50 seeds)

The GPU world model scored the ten GPU Diffusion Policy checkpoints (10k to 100k training steps) plus the two references, 50 seeds each, with matched actions and both bounds. World model: three dynamics-training seeds on the same autoencoder (seed 0 from run 2, seeds 1 and 2 from run 5), mean ± std:

| Metric | GPU world model | Physics oracle (upper bound) | Frozen world (lower bound) |
| --- | --- | --- | --- |
| Spearman | 0.79 ± 0.06 (0.88, 0.75, 0.74) | 0.80 | 0.05 |
| Pearson | 0.995 ± 0.001 | 0.994 | n/a (constant) |
| Mean absolute coverage gap | 0.055 ± 0.004 | **0.025** | 0.577 |
| MMRV (lower is better) | 0.032 ± 0.011 | **0.023** | 0.180 |
| Diffusion Policy replay error, 50 / 100 steps, cm | 2.1 / 4.9 | 0.0 / 0.0 | 8.0 / 11.7 |

**At GPU scale the world model ranks these policies about as well as exact physics does** (Spearman 0.79 ± 0.06 vs 0.80), though with a somewhat higher worst-case rank violation (MMRV 0.032 ± 0.011 vs 0.023). The first training seed alone looked better than physics (Spearman 0.88, MMRV 0.018); the two extra seeds show that was partly luck, which is why every headline number here now comes with seeds. The GPU checkpoints are close to each other (true coverage 0.70 to 0.91), so their order is at the benchmark's noise floor: even physics started from the true state reorders them, because a policy inside a world model observes velocities estimated from poses and Push-T contact amplifies small differences. What still separates the world model from physics is **bias**: it scores good policies about 0.06 coverage too low (0.025 for the oracle), and its replay error on Diffusion Policy states is 2.1 cm after 1 s. Under the earlier v0 protocol (run 1) the same model gave Spearman 0.85, gap 0.049, MMRV 0.021. Files: `results/kaggle_run2_gpu.json`, `results/kaggle_run1_gpu.json`, `results/fidelity_v01_wm_gpu_s{1,2}.json`.

### A second policy family, and both families at once (Kaggle runs 4 and 6)

Every policy above is a Diffusion Policy checkpoint. `--expert-eps` adds a different family: Modo's scripted planner, observing only the (probed) state, with a fraction `eps` of its actions replaced by random ones (eps = 0, 0.1, 0.25, 0.5, 0.75). GPU world model (seed 0), v0.1 protocol:

| Policy pool | Seeds | World model Spearman / MMRV / gap | Oracle Spearman / MMRV / gap |
| --- | --- | --- | --- |
| Expert family + `random`, `hold` (7 policies, run 4) | 30 | 0.96 / 0.001 / 0.076 | 1.00 / 0.000 / 0.010 |
| Both families together (10 DP + 5 expert + 2 references = 17, run 6) | 50 | 0.84 / 0.039 / 0.070 | 0.91 / 0.017 / 0.021 |

![Physics vs world-model coverage per policy, by family](https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/paper/figures/fig_family_scatter.png)

Within the expert family, whose members are far apart in quality, the world model orders everything correctly. **Across families it makes a systematic mistake**: it under-rates the clean expert much more than the Diffusion Policies (0.80 imagined vs 0.95 true, against about 0.07 too low for the Diffusion Policies), so the best policy in physics lands in the middle of the Diffusion Policy pack in imagination. The world model's bias depends on *how* a policy moves, not only on how good it is, which is exactly the failure a world-model evaluator must not have when comparing different algorithms. Files: `results/fidelity_expert_family_*.json`, `results/fidelity_mixed_families_*.json`.

### Does more varied training data fix the family bias? (Kaggle runs 7 and 8)

The same test on a 10-policy mixed pool (5 Diffusion Policy checkpoints, the planner at eps = 0, 0.25, 0.5, `random`, `hold`; 30 start states each), comparing GPU world models whose dynamics saw only random interaction (3 seeds) with ones that also saw 20% scripted-expert episodes (500 of 2,500; 2 seeds):

| World model | Spearman | MMRV | Mean abs. gap | Clean planner, imagined (true 0.944) | Planner-family bias |
| --- | --- | --- | --- | --- | --- |
| Physics oracle | 1.00 | 0.000 | 0.021 | 0.937 | −0.012 |
| Random + 20% expert data | 0.92 ± 0.01 | 0.032 ± 0.004 | 0.032 ± 0.005 | 0.891, 0.863 | −0.025 |
| Random data only | 0.84 ± 0.06 | 0.057 ± 0.012 | 0.052 ± 0.004 | 0.809, 0.796, 0.827 | −0.072 |

**Yes, at GPU scale it does.** Adding expert episodes roughly halves the under-rating of the clean planner (from about −0.13 to −0.07), cuts the scoring gap and MMRV by about 40%, and raises Spearman from 0.84 to 0.92, close to the oracle on this pool. The small CPU models did not show this (above), so the data-coverage effect appears once the model has the capacity to use the extra data. Together with the ensemble result below, this points to the same conclusion: the family bias comes from what the training data covers, not from which random seed was drawn, so the remedy is data and the check is ground truth. The two runs scored the same policies on different machines and their ground-truth coverages differ by up to 0.004; each model's gap is measured against its own run's ground truth. Files: `results/fidelity_datamix_*.json`, summary `results/datamix_family_bias_summary.json` (`benchmarks/compare_family_bias.py`).

### How much expert data? (Kaggle runs 9, 10, 16, 23 and 29)

The same 10-policy pool and protocol, now with dynamics trained on 10% to 80% scripted-expert episodes (2,500 episodes in total). Mean ± std over dynamics seeds; 0% and the first two 20% seeds are the models above:

| Expert share in training | Seeds | Spearman | MMRV | Mean abs. gap | Clean planner, imagined (true 0.944) |
| --- | --- | --- | --- | --- | --- |
| 0% (random only) | 3 | 0.84 ± 0.06 | 0.057 ± 0.012 | 0.052 ± 0.004 | 0.811 |
| 10% | 3 | 0.91 ± 0.01 | 0.033 ± 0.004 | 0.047 ± 0.006 | 0.853 |
| 20% | 3 | 0.92 ± 0.01 | 0.036 ± 0.007 | 0.034 ± 0.005 | 0.878 |
| 30% | 3 | 0.95 ± 0.03 | 0.020 ± 0.011 | 0.028 ± 0.005 | 0.899 |
| 40% | 3 | 0.96 ± 0.03 | 0.017 ± 0.008 | 0.035 ± 0.004 | 0.914 |
| 60% | 3 | 0.93 ± 0.02 | 0.024 ± 0.007 | 0.030 ± 0.005 | 0.937 |
| 80% | 3 | 0.89 ± 0.06 | 0.035 ± 0.010 | 0.034 ± 0.003 | 0.936 |
| Physics oracle | – | 1.00 | 0.000 | 0.021 | 0.937 |

**The ranking peaks at 30% to 40% expert data, then gets worse again.** Ten percent already gives most of the gain over random-only data. Two of the three 40% seeds reach Spearman 0.98 and MMRV 0.011; the third reaches 0.92 and 0.028. The 30% row (Spearman 0.95, MMRV 0.020) is now within noise of 40%. Past 40%, the clean planner's score keeps getting more accurate (0.937 at 60% and 0.936 at 80%, against 0.944 in physics), but the ranking does not: one 80% seed falls to Spearman 0.82, and the mean at 80% (0.89) is back near the 10% row. The bias flips sign along the way. With little expert data the world model under-rates every family; with 60% and 80% it over-rates the Diffusion Policy checkpoints by about 0.04 to 0.06 coverage (`results/dose_family_bias_summary.json`), so their order against each other and against the planner breaks. More data of one kind fixes that kind's score and moves the error to the others. Seed-to-seed spread is as large as the differences between neighbouring rows, so read the shape of the curve, not single points. Files: `results/fidelity_dose_wm_*.json`, summary `results/expert_dose_response_summary.json`, per-family bias `results/dose_family_bias_summary.json`.

**A larger dynamics network does as well with less expert data (Kaggle runs 15 and 18).** A world model with a 256-wide dynamics network scores Spearman 0.98 ± 0.01 and MMRV 0.010 ± 0.005 with 20% expert data over three training seeds (0.96, 0.99 and 0.98; MMRV 0.004, 0.014 and 0.011; Kaggle runs 15, 32 and 35), and 0.96 and 0.012 with 40% (one seed). With 20% expert data the large model matches the best small models trained on 40% (Spearman 0.98 on two of three seeds), so the lead from the first seed holds. Its family bias stays small: it over-rates the Diffusion Policy checkpoints by 0.027 ± 0.010 coverage and the scripted planner family by 0.007 ± 0.005, and scores the clean planner at 0.925 ± 0.009 against 0.944 in physics. Capacity alone does not do this (Kaggle run 30): the same large network trained on random interaction only scores Spearman 0.79 and 0.93 (MMRV 0.059 and 0.028) for two seeds, in the range of the small random-only models, and under-rates the clean planner (0.81 and 0.82 against 0.94). The larger network helps when it also sees expert data. Files: `results/fidelity_capacity_wm_big_*.json`.

### LeRobot's own Diffusion Policy on Modo (Kaggle run 3)

LeRobot's Diffusion Policy (`--policy.type=diffusion`, 128×128 pixels plus pusher position, 2-frame history, 40k steps at batch 64 on one T4) trained on [`clickpclick/modo-pusht-expert-lerobot-pixels`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot-pixels) and evaluated through the EnvHub Space with `lerobot-eval` reaches **68% success (34 of 50 episodes, 95% CI 54 to 79%)**. Our own state-based Diffusion Policy reaches 92%; LeRobot's learns from images and sees the block only through the camera. Checkpoint: [`clickpclick/modo-pusht-diffusion`](https://huggingface.co/clickpclick/modo-pusht-diffusion).

### Diffusion decoder: a negative result

The CPU world model's frames blur after about 25 steps, so we trained a 5.1M-parameter conditional diffusion decoder (`modo_sim/neural/diffusion_decoder.py`, 40k steps, 10 DDIM steps) on the GPU world model's latents. On 128 held-out windows it did **not** help: the GPU model's own deterministic decoder is already as sharp as the real frames (image-gradient ratio 1.005 to 1.009, where 1.0 means as sharp as reality), and the diffusion decoder matches that sharpness (1.006 to 1.015) with lower PSNR at short horizons (35.9 vs 44.2 dB on real latents, 33.0 vs 34.4 dB at 10 steps) and equal PSNR at 25 and 50 steps (30.2 vs 30.4, 27.1 vs 27.0 dB). More data and a wider autoencoder removed the blur that motivated it, so World Model v0 keeps its deterministic decoder. The decoder code stays in the repository for future, more uncertain tasks.

### Can a world model tell when it is wrong? (hallucination signals)

`benchmarks/eval_hallucination.py` tests the self-checks proposed by Hansen and Wang (2026) against the true error, which on Modo is free: the T-block position the model predicts is compared with MuJoCo's. Three CPU World Model v0 seeds (same encoder) roll out 256 windows of 50 steps each; the signals are ensemble disagreement (spread of the three seeds' predicted block positions), round-trip error (probe of a latent vs probe of the re-encoded decoded frame) and inverse-action error (a small inverse model's action vs the action given). Results in `results/hallucination_signals_cpu.json`:

| Signal | Held-out random data: Spearman / AUROC (error > 1 cm) | Unseen expert data: Spearman / AUROC |
| --- | --- | --- |
| Ensemble disagreement | 0.57 / 0.77 | **0.69 / 0.84** |
| Round-trip probe error | 0.46 / 0.72 | 0.29 / 0.64 |
| Inverse-action error | 0.04 / 0.53 | -0.03 / 0.49 |

Ensemble disagreement is the useful signal, and it gets *better* on expert data the model never trained on, which is where the model is most wrong (true block error 3.2 cm at 50 steps vs 2.5 cm on random data). Round-trip error helps on familiar data but fades with horizon on unseen data. Inverse-action error says nothing at this scale.

**At GPU scale (Kaggle run 19)** the same test on two three-seed ensembles of the GPU world models (10% and 40% expert data) gives the same order and stronger numbers. Ensemble disagreement reaches AUROC 0.86 and 0.90 on held-out random data and 0.89 and 0.90 on unseen expert data (Spearman 0.65 to 0.76). Round-trip error stays weaker (AUROC 0.68 to 0.79) and inverse-action error stays at chance (0.52 to 0.54). File: `results/hallucination_signals_gpu_ensembles.json`.

Run it on your own models:

```bash
python benchmarks/eval_hallucination.py --models wm_a.pt wm_b.pt wm_c.pt \
    --cache cache_64.npz --expert-data data/hf/pusht_expert --out signals.json
```

### Seed ensembles know which steps are hard, not which scores are wrong

Ensemble disagreement ranks a world model's step-level errors well (above). Two follow-up tests ask the question a user actually has: *can the ensemble tell me when a policy score or a whole evaluation should not be trusted?* Recent work disagrees on this: one study finds that disagreement ranks errors but understates them (Singh, 2026), another that it misses physics changes in frozen-feature world models on Push-T (Khan and Šiljak, 2026). Modo can settle it exactly, because the true error is known.

**Policy scores (Push-L, three CPU dynamics seeds, 12 policies, 20 start states each).** The clean scripted planner scores 0.946 coverage in MuJoCo and 0.338, 0.327 and 0.312 in the three world models: the largest error in the pool (−0.62) with the second-smallest seed spread (0.010). Across the 12 policies, seed spread of the imagined score barely tracks the size of the scoring error (Spearman 0.16), and disagreement on open-loop replays of each policy's own actions tracks it *negatively* (−0.48), even though it tracks the replay error itself (0.85). The planner's actions replay no worse than the Diffusion Policy's (6.6 vs 6.9 to 8.6 cm mean T-block error); its score collapses only when it acts on imagined states. Its one-sigma coverage is 15% (68% if calibrated): the spread is about half the true error. Files: `results/ensemble_score_spread_pushl_cpu.json`, `results/policy_uncertainty_pushl_cpu.json` (`benchmarks/policy_uncertainty.py`).

**Physics changes (Push-T, three CPU seeds, 30 held-out random episodes per world, `benchmarks/dynamics_shift.py`):**

| World | True T-block error at 50 steps | Ensemble spread at 50 steps | Disagreement tells this world from nominal (AUROC) | Disagreement ranks errors inside this world (AUROC, error > 1 cm) |
| --- | --- | --- | --- | --- |
| Nominal | 2.6 cm | 1.22 cm | — | 0.81 |
| Slippery table (friction ×0.3) | 7.2 cm | 1.78 cm | 0.53 | 0.85 |
| Sticky table (friction ×3) | 5.2 cm | 1.34 cm | 0.50 | 0.88 |
| Heavy block (mass ×3) | 3.2 cm | 1.27 cm | 0.50 | 0.83 |
| Dim key light (physics unchanged) | 2.9 cm | 1.32 cm | 0.54 | 0.66 |

A slippery table almost triples the error and a sticky one doubles it, yet disagreement cannot tell either world from the nominal one (AUROC 0.50 to 0.54, chance is 0.5); it still ranks the hard steps *inside* each world. Round-trip error behaves the same. So seeds trained on the same data share the same blind spots: the ensemble measures difficulty within the training world, not distance from it. A score from a learned world model therefore needs a ground-truth check, which is what the Fidelity Benchmark provides. Results: `results/dynamics_shift_cpu.json`.

### Score your own world model

Any world model can be scored, whatever its architecture. Subclass `WorldModelAPI` in `benchmarks/world_model_api.py` and implement two methods: `reset(frames, actions)` receives the first real frames of an episode and the actions between them, and `step(action)` imagines one 20 ms step. Both return the pose the model sees, `[pusher_x, pusher_y, t_x, t_y, cos(yaw), sin(yaw)]` in metres; how the model gets it (a probe on latents, a pose estimator on decoded frames) is up to you.

```python
from benchmarks.world_model_api import WorldModelAPI

class MyWorldModel(WorldModelAPI):
    name, context = "my_wm", 2
    def reset(self, frames, actions, states=None): ...   # frames: (2, 128, 128, 3) uint8 -> poses (2, 6)
    def step(self, action): ...                          # delta action (2,) -> pose (6,)
```

```bash
python benchmarks/fidelity.py --world-model my_package.my_module:MyWorldModel --policies dp_pusht_state_step*.pt
```

**Leaderboard:** the public policy set is on Hugging Face as [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit); results and the submission steps are in [`benchmarks/LEADERBOARD.md`](benchmarks/LEADERBOARD.md).

Two reference models bracket every result: `--world-model oracle` runs MuJoCo itself from the true state (upper bound, it should match ground truth almost perfectly) and `--world-model frozen` moves the pusher but never the block (lower bound).

## Vectorized environments

Run many copies at once for faster training and data collection:

```python
import modo_sim

if __name__ == "__main__":  # needed for "async" on Windows and macOS
    envs = modo_sim.make_vec(num_envs=8, vectorization_mode="async", obs_mode="rgb_state")
    obs, info = envs.reset(seed=0)            # obs["rgb"] has shape (8, 128, 128, 3)
    obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
    envs.close()
```

`"async"` puts each copy in its own process and pays off for image observations; for cheap state-only runs, `"sync"` is often as fast.

## Datasets

Recorded datasets are published at [huggingface.co/datasets/clickpclick/modo-pusht](https://huggingface.co/datasets/clickpclick/modo-pusht).

`scripts/generate_dataset.py` records episodes in parallel, one compressed `.npz` file per episode (1,000 per `chunk_XXX` folder) (`rgb`, `state`, `action`, `reward`, `coverage`, `success`, `seed`) plus a `metadata.json`:

```bash
# World-model training data: 10,000 random-interaction episodes of 200 steps
python scripts/generate_dataset.py --policy random --episodes 10000 --workers 8 --out data/pusht_random

# Imitation-learning data: solved expert demonstrations
python scripts/generate_dataset.py --policy expert --episodes 1000 --workers 8 --out data/pusht_expert
```

| Policy | What it does | Pilot run (2 CPU cores) |
| --- | --- | --- |
| `random` | scripted pushes that move the block around the table while keeping it in view | 40 episodes in 1.4 min; block moving in 31% of steps; 1.4 MB per episode |
| `expert` | `PushTExpert` solving the task | 10 episodes in 1.1 min; 100% success |

At that rate, 10,000 random episodes take about 1.5 hours on an 8-core PC and about 14 GB of disk. Every episode is reproducible from its seed, and an interrupted run resumes where it stopped. Load one with `modo_sim.data.load_episode(path)`.

### LeRobot EnvHub

Modo is on [LeRobot EnvHub](https://huggingface.co/docs/lerobot/envhub) as the Space [`clickpclick/modo-pusht-env`](https://huggingface.co/spaces/clickpclick/modo-pusht-env) (source: `envhub_space/`), listed in LeRobot's [EnvHub environments](https://huggingface.co/collections/lerobot/envhub-environments-6ad0f5bf3fac8dbe626c17dc) collection. With LeRobot from GitHub main:

```bash
pip install -r https://huggingface.co/spaces/clickpclick/modo-pusht-env/resolve/main/requirements.txt
MUJOCO_GL=egl lerobot-eval --policy.path=<checkpoint> --env.type=envhub \
  --env.hub_path=clickpclick/modo-pusht-env@<commit> --env.trust_remote_code=true
```

### LeRobot format

`scripts/export_lerobot.py` converts the episodes into a [LeRobot](https://github.com/huggingface/lerobot) v3 dataset (128x128 video, pusher position, full 11-D state, position and delta actions, reward, coverage, success), so LeRobot's own policies can train on Modo data directly:

```bash
pip install "lerobot[dataset]"
python scripts/export_lerobot.py --src data/pusht_expert --repo-id <user>/modo-pusht-expert-lerobot [--push]
```

## Task definition: ModoPushT-v0

| Item | Value |
| --- | --- |
| Action | `Box(-1, 1, (2,))`. `action_mode="delta"` (default): pusher move, 1.0 = 0.02 m per step. `action_mode="position"`: absolute pusher target, [-1, 1] spans the workspace (&plusmn;0.315 m) |
| Control rate | 50 Hz (10 physics substeps of 2 ms) |
| Episode length | 300 steps (6 s simulated) |
| Table friction | the block has Coulomb friction, so it stops within a few millimetres after a gentle push ends |
| Observation, `state` | 11 values: pusher x, y, vx, vy; T x, y, cos yaw, sin yaw, vx, vy, yaw rate |
| Observation, `rgb_state` | the state plus a 128 x 128 RGB image from an overhead camera |
| Reward | minus T-to-target distance, plus an orientation bonus in [0, 0.5], plus 10 on success |
| Success | the block covers at least 95% of the target area (`success_coverage=0.95`, adjustable) |
| Extra metrics in `info` | `coverage` (share of the target area covered by the block) and `iou` |

Success uses the same coverage rule as most Push-T benchmarks. For scale: a block shifted 1 cm, or turned about 9 degrees, from the target covers under 90% of it. Pass `success_coverage=0.9` to `gym.make` for an easier variant.

## Second task: ModoPushL-v0

![A scripted expert solving ModoPushL-v0](https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/demo_rollout_pushl.gif)

Same API, actions, 11-D state, reward and success rule as Push-T. The block is an L made of the same two boxes as the T (same area), with the short arm moved to one end, so it is asymmetric and turns differently when pushed. Every tool takes `--env-id ModoPushL-v0`:

```bash
python scripts/generate_dataset.py --env-id ModoPushL-v0 --policy expert --episodes 600 --out data/pushl_expert
python examples/train_diffusion.py --env-id ModoPushL-v0 --data data/pushl_expert
python benchmarks/fidelity.py --env-id ModoPushL-v0 --world-model oracle --policies runs/pushl_dp/dp_pushl_step*.pt
```

First results, all on a laptop-class CPU (2 cores):

| What | Result |
| --- | --- |
| Scripted expert (`PushTExpert`, unchanged) | solves 593 of 600 seeds (99%) within 300 steps; median 152 steps |
| Diffusion Policy (small, 21k steps, 593 demos) | 22% success, 0.69 final coverage on 50 unseen seeds (the same recipe reaches 48% on Push-T with 958 demos and 30k steps) |
| World Model v0 (400 random episodes) | T-block error 0.35 / 0.82 / 4.0 cm at 1 / 10 / 50 steps (Push-T: 0.35 / 0.78 / 2.65) |

Fidelity Benchmark v0.1 on Push-L: 7 Diffusion Policy checkpoints (3k to 21k steps) plus `random` and `hold`, 20 seeds. The random-data world model was trained with three dynamics seeds (same autoencoder), mean ± std; the mixed-data model is one run:

| Metric | Random data (n=3) | Random + 25% expert (n=1) | Physics oracle | Frozen world |
| --- | --- | --- | --- | --- |
| Spearman | 0.88 ± 0.01 | 0.90 | 0.98 | -0.57 |
| MMRV (lower is better) | **0.064 ± 0.013** | 0.086 | 0.007 | 0.230 |
| Mean absolute coverage gap | **0.102 ± 0.010** | 0.115 | 0.013 | 0.197 |
| Diffusion Policy replay error, 50 / 100 steps, cm | 5.0 ± 0.2 / 10.2 ± 0.3 | 4.5 / 10.5 | 0.0 / 0.1 | 10.0 / 14.3 |

The world model's ranking carries over to the second task at the Push-T level (Spearman 0.88 ± 0.01 here, 0.87 ± 0.01 on Push-T with the same recipe), but its scoring bias is larger (coverage gap 0.10 vs 0.03 for the oracle) and it drifts faster on the L. As on Push-T, adding expert data lowers short-term replay error and does not improve ranking. The oracle ceiling is higher here (0.98 vs 0.94) because these 9 policies are more spread out in quality. **Mixed families on Push-L.** Adding the scripted expert at eps = 0, 0.25 and 0.5 to the 9 policies above (12 policies, 20 seeds, random-data model seed 0) breaks the world model's ranking: Spearman 0.71 and MMRV 0.27, against 0.99 and 0.006 for the oracle. It scores the clean expert at 0.34 coverage against 0.95 in physics, while it under-rates the Diffusion Policies by about 0.1. The family-dependent bias seen at GPU scale on Push-T is much larger for this small CPU model on the L. Files: `results/fidelity_pushl_mixed_families_*.json`.

Files: `results/fidelity_pushl_cpu_*.json` (`wm`, `wm_s1`, `wm_s2` are the three random-data seeds), `results/world_model_pushl_cpu_*.json`, `results/diffusion_policy_pushl_cpu_eval.json`.

**Push-L at GPU scale (Kaggle runs 17, 21, 22, 31, 33 and 34).** GPU world models (2,500 Push-L episodes, autoencoder from scratch, 30k dynamics steps) repair the broken mixed-family ranking. On a 10-policy pool (5 Push-L Diffusion Policy checkpoints from 20k to 100k steps, the planner at eps = 0, 0.25 and 0.5, `random`, `hold`; 30 start states), three dynamics seeds per model give, as mean ± std: random data, Spearman 0.94 ± 0.03 and MMRV 0.036 ± 0.027; 20% expert data, 0.97 ± 0.01 and 0.016 ± 0.021. The physics oracle scores 0.94 and 0.013 on the same pool. The oracle is not at 1.00 here; the likely reason is that four of the five Diffusion Policy checkpoints score within about 0.05 coverage of each other in physics, so a second physics run (0.66 to 0.80 for them) already reorders them. The clean planner is still under-rated, and more so than the first seed showed: the random-data models score it 0.86, 0.66 and 0.66 (mean coverage gap 0.09 ± 0.05), the 20% expert models 0.80, 0.81 and 0.76 (gap 0.04 ± 0.01), against 0.95 in physics and 0.34 for the small CPU model. On Push-L, expert data mainly makes the scores steadier across seeds and closer to physics; the ranking is good with both. Seed-1 models (run 22) reach T-block error 1.43 and 1.61 cm at 50 steps on held-out random episodes, seed-2 models (run 31) 1.50 and 1.86 cm. Files: `results/fidelity_pushl_gpu_*.json`, `results/kaggle_run22_wm_eval.json`, `results/kaggle_run31_wm_eval.json`.

## Third task: ModoPushTPosts-v0

![A scripted expert solving ModoPushTPosts-v0](https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/demo_rollout_pusht_posts.gif)

Push-T with four fixed posts (radius 2 cm) at 17 cm from the target, one on each side. The block and the pusher never start inside or within 1 cm of a post; otherwise the API, 11-D state, actions, reward and success rule are the same as Push-T (the posts are static, so they are not in the state). The block now meets two kinds of contact: the pusher, and the posts, which it slides along, pivots around or gets wedged between. Every tool takes `--env-id ModoPushTPosts-v0`:

```bash
python scripts/generate_dataset.py --env-id ModoPushTPosts-v0 --policy expert --episodes 600 --out data/posts_expert
python benchmarks/fidelity.py --env-id ModoPushTPosts-v0 --world-model oracle --expert-eps 0 0.25 0.5
```

The same scripted expert, which solves 49 of 50 Push-T seeds, solves **33 of 50** seeds here within 300 steps (median 221 steps when solved, mean final coverage 0.86). The block touches a post in 39 of the 50 episodes. In the failures the block is either almost placed (coverage near 0.88) while the pusher catches on a post, or pinned between posts where no push frees it. Adding the posts changes nothing for the other tasks: Push-T and Push-L start from exactly the same states as before. File: `results/pusht_posts_expert_eval.json`.

**Posts datasets (Kaggle run 25).** 600 expert episodes (300 steps max, 128×128 images, 1.05 GB) with success rate 0.57 and mean contact fraction 0.175, and 2,500 random episodes (200 steps max, 3.7 GB, no successes, mean contact fraction 0.26). These are the training data for posts-task world models. File: `results/posts_datasets_kaggle_run25.json`.

**First policy and world models on the posts task (Kaggle run 27).** A state-based Diffusion Policy trained for 100k steps on 343 expert episodes (68,572 windows) succeeds on **42%** of 50 unseen seeds (mean final coverage 0.76), against 66% for the scripted expert it imitates; on Push-T the same recipe reaches 92%. World models with the Push-L GPU recipe (about 100 to 107 minutes each on a T4) predict the T-block with 0.44 to 0.49 cm error after 10 steps and 2.0 to 2.6 cm after 50 steps: 0.44 and 2.3 cm (random data only) and 0.49 and 2.3 cm (20% expert episodes) for training seed 0 (Kaggle run 26b), 0.49 and 2.6 cm and 0.47 and 2.0 cm for seed 1 (run 27). All four models are on Hugging Face as [`clickpclick/modo-posts-world-models`](https://huggingface.co/clickpclick/modo-posts-world-models). Their Fidelity Benchmark on this task (Kaggle run 28) is next. Files: `results/posts_policy_and_world_models_seed1_kaggle_run27.json`, `results/posts_world_models_seed0_kaggle_run26b.json`.

## Architecture

```text
modo-sim/
├── modo_sim/
│   ├── env/
│   │   ├── base_env.py          # ModoEnv / ModoPushTEnv ("ModoPushT-v0")
│   │   └── rpc_server.py        # JSON-over-HTTP RPC stub for remote rollouts
│   ├── physics/
│   │   ├── mujoco_backend.py    # Deterministic MuJoCo wrapper, pose contract, coverage/IoU
│   │   └── assets/push_t.xml    # Self-contained Push-T scene (primitives only)
│   ├── render/
│   │   └── gs_renderer.py       # BaseRenderer, MuJoCoRenderer, GaussianSplatRenderer (3DGS)
│   ├── neural/
│   │   └── __init__.py          # ConsistencyWorldModel stub (Phase 2)
│   ├── experts.py               # PushTExpert: privileged push-primitive planner
│   ├── data.py                  # RandomInteractionPolicy, collect_episode, load_episode
│   └── vector.py                # make_vec: batched environments
├── examples/
│   ├── demo_rollout.py          # FPS benchmark, solved-episode GIF, expert success rate
│   ├── train_ppo.py             # Stable-Baselines3 PPO, no Modo-specific glue
│   └── train_bc.py              # Behaviour cloning baseline on the expert demos
├── scripts/
│   └── generate_dataset.py      # Parallel dataset generation
└── tests/
    └── test_env.py
```

**Key contracts**

- **Pose contract:** `env.unwrapped.get_object_poses()` returns `{"pusher": {...}, "t_block": {...}}`, each with `position` (3,) and `quaternion` (4,) as `[w, x, y, z]`. A 3DGS renderer binds Gaussian clouds to these poses.
- **Swappable renderer:** `gym.make("ModoPushT-v0", render_backend="3dgs")` renders the same scene with 3D Gaussian Splatting instead of MuJoCo, with no API change. The Gaussians are built from the MuJoCo geoms (or loaded from a standard 3DGS `.ply`, see `scripts/make_gs_scene.py`) and move with the pose contract; about 0.045 s per 128×128 frame on one CPU thread. Over three 106 to 299-step expert episodes the T-block in the 3DGS frame overlaps the MuJoCo one at IoU 0.82 to 0.83 with no drift (first vs last 20 steps: 0.81 to 0.84 both) and its centre stays within 1.1 px (`results/gs_vs_mujoco_drift.json`). **Splats learned from 2D images:** `scripts/fit_gs_scene.py` does the actual 3DGS training step. It photographs the static table scene, the T-block and the pusher each from 36 viewpoints (96×96, other movable objects hidden, segmentation masks as mattes), fits Gaussians to the photos from random points with a differentiable rasterizer (`modo_sim/render/gs_fit.py`, CPU, no geometry read from the simulator), moves each object's Gaussians into its body frame and writes one `.ply` (`scenes/push_t_fitted.ply`, 8,430 Gaussians, 12 minutes on two CPU cores). Held-out views: 25.6 dB (table scene), 31.0 dB (T-block), 34.1 dB (pusher). Against MuJoCo's own camera over three expert episodes the learned scene scores 18.1 dB PSNR and 0.914 T-block mask IoU, against 13.6 dB and 0.829 for the procedural scene, with no drift (IoU 0.89 to 0.92 in the first 20 steps, 0.92 to 0.95 in the last 20). It misses the table's checker texture at this resolution and the moving shadows, since splats are unlit (`results/gs_fitted_eval.json`, `results/gs_fitted_vs_mujoco.png`: MuJoCo, procedural, learned). **A real T from public robot videos (real-to-sim, no capture needed):** `scripts/real2sim/` takes the real Push-T demonstrations recorded for Diffusion Policy (UR5 robot, 3D-printed red T, one fixed camera; the Open X-Embodiment copy on Google Cloud), with no camera calibration given. It segments the red T, then jointly fits the camera (position, angle, focal length) and the T's planar pose in every frame by matching rendered silhouettes of Modo's T to the masks (87 frames, silhouette IoU 0.62 at 80×60), fits a colour to each of 4,667 surface points from 44 frames, and checks on 43 held-out frames: re-rendered T pixels match the real ones at 28.2 dB PSNR, with silhouette IoU 0.53 at full 320×240 resolution (`results/real_t_appearance_eval.json`, `results/real_t_rerender.png`: real frame and re-rendered T). The real T's splats then replace Modo's T in `scenes/push_t_real_t.ply`, so `render_backend="3dgs"` shows the real 3D-printed T moving under MuJoCo physics (`results/gs_real_t_in_modo.png`: MuJoCo, learned scene, real T). Limits: the T is a uniform matte red, so learned colours beat one flat colour by only 0.1 dB; poses come from 4-pixel-coarse silhouettes; and the camera only sees the T from one elevation.
- **Scripted expert:** `PushTExpert(env.unwrapped.backend)` reads true simulator state and plans pushes in a scratch copy of the simulation. Use it for demos and demonstration datasets, not as a learned baseline.

## Roadmap

| Phase | When | What | Gate |
| --- | --- | --- | --- |
| 0 | Dec 2026 | MuJoCo Push-T, pose contract, stubs | Done |
| 1 | Dec 2026 | Done: public repo, expert, PPO and BC baselines, vectorised envs, dataset generator, 10k random + 1k expert episodes on Hugging Face, Zenodo DOI | Anyone can install, train and download data (passed) |
| 1.5 | Dec 2026 to Feb 2027 | Done: 3DGS render backend bound to the pose contract, `.ply` I/O, splats learned from multi-view 2D images (`scripts/fit_gs_scene.py`). Real T from public robot videos (`scripts/real2sim/`). Next: finer calibration, view-dependent colour, real table and pusher | 3DGS replays a MuJoCo rollout without drift (passed, procedural and learned splats) |
| 2 | Dec 2026 to 2027 | Started: World Model v0 (latent dynamics + state probe). Done: GPU-scale training, diffusion decoder (no gain, see above), second task (Push-L), third task (Push-T with posts), expert-data dose response. Gate passed (Kaggle run 36): a policy trained on imagined demos reaches 81% success in MuJoCo vs 86% from real demos. Next: world models for the posts task, more policy families, a planner that acts without physics | A policy trained inside it works in MuJoCo |
| 3 | Dec 2026 to 2027 | Started: Fidelity Benchmark v0 (Spearman 0.92 on 12 policies). Done: technical report, public leaderboard and policy kit, second task (Push-L), scripted-expert policy family, Push-L at GPU scale. Next: Fidelity Benchmark on the posts task | World-model scores predict MuJoCo scores |

## Headless rendering (`MUJOCO_GL`)

- **Windows:** in a normal desktop session MuJoCo uses the native OpenGL context automatically. For headless or CI runs, set `MUJOCO_GL=osmesa` (with OSMesa available) or use `obs_mode="state"`.
- **Linux headless / SSH / Docker:** `export MUJOCO_GL=egl` (GPU) or `export MUJOCO_GL=osmesa` (CPU) before starting Python.

## Changelog

**Unreleased**
- Phase 2 gate passed: `examples/imagined_demos.py` collects expert demos inside a world model; a Diffusion Policy trained on them reaches 81% success in MuJoCo (Kaggle run 36).
- Three seeds for every expert-data share from 10% to 80%, three seeds for the Push-L GPU models, Posts datasets (Kaggle runs 25, 29, 33, 34).
- Posts task: Diffusion Policy (42% success) and two seed-1 world models (Kaggle run 27); large world model with 20% expert data now over three seeds, Spearman 0.98 ± 0.01 (Kaggle runs 32 and 35).
- `CONTRIBUTING.md` and good-first-issue tasks.

**0.6.0** (13 December 2026)
- Third task, `ModoPushTPosts-v0`: Push-T with four fixed posts; start states are sampled clear of the posts, and Push-T and Push-L start states are unchanged.
- Colab quickstart notebook (`notebooks/colab_quickstart.ipynb`): expert rollout, a dataset episode and a small Fidelity Benchmark in about 10 minutes.
- New results in this README: expert-data dose response up to 80%, a larger dynamics network, hallucination signals on GPU ensembles, and Push-L at GPU scale (Kaggle runs 16 to 24).
- Citation title now matches the technical report.

**0.5.0** (13 December 2026)
- `render_backend="3dgs"` now works: a 3D Gaussian Splatting renderer bound to the pose contract, `.ply` scene I/O and `scripts/make_gs_scene.py`; `scripts/fit_gs_scene.py` learns the splats from multi-view 2D images; `scripts/real2sim/` learns the real T from public robot videos.
- `benchmarks/eval_hallucination.py`: tests whether ensemble disagreement, round-trip and inverse-action signals predict a world model's true error.
- `benchmarks/plot_paper_figures.py`: regenerates the paper figures from `results/`.
- `benchmarks/policy_uncertainty.py` and `benchmarks/dynamics_shift.py`: test whether ensemble disagreement flags wrong policy scores and physics changes (it does not), and `benchmarks/compare_family_bias.py` for per-family scoring bias.
- Second task, `ModoPushL-v0` (L-shaped block), with `--env-id` in the dataset, training, demo and fidelity tools.
- Fidelity Benchmark: scripted-expert policy family (`--expert-eps`), parallel evaluation (`--workers`), public policy kit `clickpclick/modo-fidelity-kit` and a leaderboard (`benchmarks/LEADERBOARD.md`).

**0.4.0** (10 December 2026)
- `action_mode="position"` (absolute pusher targets) next to the default `"delta"`.
- Diffusion Policy baseline: 92% success on 100 unseen seeds (100k steps on a free Kaggle T4).
- World Model v0 (autoencoder, state probe, latent dynamics), trained on CPU and on a free Kaggle T4; a diffusion decoder for its latents (a negative result at this scale).
- Fidelity Benchmark v0.1: matched actions, physics-oracle and frozen-world references, pluggable `WorldModelAPI`, cached ground truth.
- LeRobot: v3 export, two datasets on the Hub, and an EnvHub Space listed in LeRobot's EnvHub collection.
- Technical report draft (`paper/`).

**0.3.0**
- Realistic table friction: the T-block now has Coulomb friction and more damping. Before, it slid 7 to 17 cm after the pusher stopped, like on ice; now it stops within a few millimetres after a gentle push.
- Episode length lowered from 700 to 300 steps; the expert needs a median of 151 steps (was 330).
- Added `modo_sim.make_vec` for vectorized environments.
- Added `modo_sim.data` (random-interaction policy, episode recording) and `scripts/generate_dataset.py`.

**0.2.0**
- Package renamed from `modo` to `modo_sim` (a different PyPI package is already called `modo`). Use `import modo_sim`.
- Pusher actuator gain raised (kp 200 to 800) so a full action moves the pusher about 0.02 m per step, as documented; before, it moved about 0.008 m.
- Success is now coverage-based: the block must cover at least 95% of the target (was: within 0.025 m and 0.15 rad, which allowed about 65% coverage). The `pos_tol` and `angle_tol` arguments are replaced by `success_coverage`.
- Episode length raised from 200 to 700 steps.
- Added `coverage` and `iou` to `info`.
- Added `PushTExpert` (98% success under the new rule), a rewritten demo and a PPO example. The old heuristic demo pushed the block away from the target on most seeds.

## Citation

If you use Modo in research, please cite it. The DOI [10.5281/zenodo.24980992](https://doi.org/10.5281/zenodo.24980992) always points to the latest version; v0.6.0 itself is [10.5281/zenodo.25152666](https://doi.org/10.5281/zenodo.25152666) (v0.5.0: [10.5281/zenodo.25136369](https://doi.org/10.5281/zenodo.25136369); v0.4.0: [10.5281/zenodo.25065102](https://doi.org/10.5281/zenodo.25065102); v0.3.0: [10.5281/zenodo.24980993](https://doi.org/10.5281/zenodo.24980993)). GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff); in BibTeX:

```bibtex
@software{yadav2026modo,
  author  = {Yadav, Priyanshu},
  title   = {Modo: An Open Simulator for Checking Whether Robot World Models Rank Policies Like Physics},
  year    = {2026},
  version = {0.6.0},
  url     = {https://github.com/CLICKPCLICK/modo-sim},
  doi     = {10.5281/zenodo.24980992}
}
```

## Contributing

New contributors are welcome. Start with an issue labelled [good first issue](https://github.com/CLICKPCLICK/modo-sim/labels/good%20first%20issue) and see [CONTRIBUTING.md](CONTRIBUTING.md) for set-up and pull-request steps.

## License and attribution

Copyright 2026 Priyanshu Yadav. Licensed under the Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

You are free to use, modify and redistribute Modo, including commercially. If you redistribute it or a work based on it, the licence requires you to keep the copyright notices and the attribution in [NOTICE](NOTICE). The licence does not grant rights to the name "Modo" or the author's name: forks must not present themselves as the official Modo project.
