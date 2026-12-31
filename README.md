<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/banner-dark.webp">
    <img alt="Modo: a solid T-block pushed in MuJoCo physics and a translucent T-block imagined by a world model, drifting apart" src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/banner-light.webp" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/CLICKPCLICK/modo-sim/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/CLICKPCLICK/modo-sim/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://pypi.org/project/modo-sim/"><img alt="PyPI" src="https://img.shields.io/pypi/v/modo-sim"></a>
  <a href="https://pypi.org/project/modo-sim/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/modo-sim"></a>
  <a href="https://github.com/CLICKPCLICK/modo-sim/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://doi.org/10.5281/zenodo.24980992"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24980992.svg"></a>
</p>

<p align="center">
  <a href="https://clickpclick.github.io/modo-website/"><b>Website</b></a> ·
  <a href="https://clickpclick.github.io/modo-website/how-it-works/"><b>How it works</b></a> ·
  <a href="https://clickpclick.github.io/modo-website/gallery/"><b>Tasks in 3D</b></a> ·
  <a href="https://clickpclick.github.io/modo-website/start/"><b>Docs</b></a> ·
  <a href="https://clickpclick.github.io/modo-website/benchmark/leaderboard/"><b>Leaderboard</b></a> ·
  <a href="https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics"><b>Live demo</b></a> ·
  <a href="https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/research/notebooks/colab_quickstart.ipynb"><b>Colab</b></a> ·
  <a href="https://github.com/CLICKPCLICK/modo-sim/blob/main/docs/hi/quickstart.md"><b>हिंदी</b></a>
</p>

**Can you trust a world model's opinion of your robot policy?** Modo is a free, open-source MuJoCo simulator and benchmark that checks. It runs the same policies from the same start states twice, once in physics and once inside a learned world model, and checks whether the world model ranks them the way physics does. If it does, the world model can be used as a cheap evaluator; if not, Modo shows where and how it goes wrong.

<p align="center">
  <img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/two-worlds.webp" width="100%" alt="Same start, two runs: the solid T is MuJoCo physics, the translucent T is what a world model imagines from the same frames and actions; they drift apart"><br>
  <sub><i>One start state, two runs: MuJoCo physics (solid) and a world model's imagination (translucent), given the same frames and actions. Real rollout of the kit's reference world model.</i></sub>
</p>

## Highlights

- **One command to score a world model.** Write `reset` and `step`, run `modo-eval`: Spearman, MMRV, single-episode verdicts and the policy pairs your model gets wrong, always next to the physics oracle.
- **Exact ground truth.** 11 MuJoCo tasks behind the Gymnasium API, each with a scripted expert, so every imagined score has a true score to be checked against.
- **Honest numbers.** A fixed protocol (Fidelity Protocol 1.0), locked test start states, and every number linked to the run file and notebook that produced it.
- **Works with your stack.** Gymnasium, Hugging Face Hub, LeRobot, Minari, JAX or PyTorch, and a GitHub Action for your own CI.
- **Runs on a laptop.** CPU or free Kaggle and Colab GPUs; the whole project was built that way.

**Contents:** [How it works](#how-it-works) · [Quickstart](#quickstart-5-minutes) · [Score your own world model](#score-your-own-world-model) · [What we found](#what-we-found) · [Tasks](#tasks) · [Works with](#works-with) · [Exercises](#exercises-for-students) · [Cite](#cite)

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/how-it-works-dark.png">
  <img alt="The same policy and start state go to MuJoCo physics (true score) and to the world model in closed loop (imagined score); many policies and start states are then compared by ranking (Spearman, MMRV) and by single-episode verdicts (Cohen's kappa)" src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/how-it-works-light.png" width="100%">
</picture>

Push-T and the other tasks run in MuJoCo, so the true score of every episode is known exactly. That makes them a test bench for world models: a model that ranks policies like physics here has earned some trust; one that does not shows you where it breaks. A step-by-step, interactive version is on the website: [How it works](https://clickpclick.github.io/modo-website/how-it-works/).

## Quickstart (5 minutes)

```bash
pip install modo-sim
```

<!-- smoke:start (scripts/extract_readme_snippet.py runs this code in CI) -->
```python
import gymnasium as gym
import modo_sim  # registers the Modo tasks (table below)

env = gym.make("ModoPushT-v0", obs_mode="state")      # or "rgb_state" for 128x128 images
obs, info = env.reset(seed=42)
for _ in range(5):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["coverage"], info["is_success"])            # share of the target covered; success from 0.95
env.close()
```

Watch the scripted expert solve the task:

```python
from modo_sim.experts import PushTExpert

env = gym.make("ModoPushT-v0", obs_mode="state")
obs, _ = env.reset(seed=0)
expert = PushTExpert(env.unwrapped.backend)            # plans with the true simulator state
for t in range(300):
    obs, _, terminated, truncated, info = env.step(expert(obs))
    if terminated or truncated:
        break
print(f"solved in {t + 1} steps, coverage {info['coverage']:.2f}")
```
<!-- smoke:end -->

**Troubleshooting.** If something fails (MuJoCo, rendering, a missing extra, a cache folder), run `modo-eval doctor` first. It checks the installation without using the network and prints a fix for each problem.

## Score your own world model

Write two methods, run one command. `reset` gets the first frames and returns poses; `step` gets one action and returns the next pose (pusher x and y, block x and y, cosine and sine of the block's angle, in metres). This is quick for a model that predicts poses. A video or latent world model also needs a pose reader (a tracker or a trained probe), and its score then measures the model and the reader together: report the reader and its training data with the result.

```python
# my_wm.py
import numpy as np
from modo_sim.bench.world_model_api import WorldModelAPI

class MyWorldModel(WorldModelAPI):
    name, context = "my_world_model", 2

    def reset(self, frames, actions, states=None):     # frames: (2, 128, 128, 3) uint8
        self.pose = np.array([0, 0, 0, 0, 1, 0], np.float32)   # replace: read the pose from the frames
        return np.repeat(self.pose[None], self.context, 0)     # (2, 6)

    def step(self, action):                            # one move of at most 2 cm
        self.pose[:2] = np.clip(self.pose[:2] + 0.02 * np.asarray(action), -0.315, 0.315)
        return self.pose.copy()                        # (6,)
```

```bash
pip install "modo-sim[train,bench]"   # bench pins MuJoCo 4.2.0, the build the benchmark's numbers are defined on (Python 3.11+)
modo-eval --world-model my_wm:MyWorldModel                 # quick run, a few minutes on CPU
modo-eval --world-model my_wm:MyWorldModel --track mixed   # 10 policies, 30 start states
```

You get Spearman (same order as physics?), MMRV (how much the worst swap costs), the mean gap, and the list of policy pairs your model puts in the wrong order, always next to the physics oracle. Try `--world-model kit` (the reference world model) first.

Example: the quick smoke track with the kit's reference world model on one CPU core (real output; only download progress lines removed):

```text
$ modo-eval --world-model kit
modo-eval: ModoPushT-v0, track 'quick': 3 Diffusion Policy checkpoints + random + hold, 5 start states. A smoke test, not a leaderboard track.

Checking the world model against the API...
dp_pusht_state_step10000     GT cov 0.579  WM cov 0.726  replay err cm [0.1 2.1 2.6]  (0.7 min)
dp_pusht_state_step50000     GT cov 0.862  WM cov 0.872  replay err cm [0.1 1.2 4.5]  (0.7 min)
dp_pusht_state_step100000    GT cov 0.915  WM cov 0.829  replay err cm [0.1 1.7 4.9]  (1.3 min)
random                       GT cov 0.209  WM cov 0.128  replay err cm [0.1 0.6 1.5]  (1.3 min)
hold                         GT cov 0.223  WM cov 0.148  replay err cm [0.1 0.8 2. ]  (1.3 min)

Done in 77 s. Result: modo_eval_result.json

Spearman 0.90  MMRV 0.021  mean gap 0.080  (5 policies, 5 start states)
95% interval for Spearman: [0.80, 1.00]
Core pool (without random, hold): Spearman 0.50 [0.50, 1.00], MMRV 0.035
Out of order (1 pairs more than 0.02 apart in physics; first is better in physics):
  dp_pusht_state_step100000  vs  dp_pusht_state_step50000
Episode verdicts (pass = coverage >= 0.95): agree 0.92 (chance 0.92, kappa 0.00), false pass 0.00, false fail 1.00, pass-rate bias -0.08
Largest scoring error: dp_pusht_state_step10000, over-rated by 0.15 (imagined 0.73, true 0.58).

The quick track is not a leaderboard track. For a leaderboard entry run --track mixed (or gpu).
```

<details><summary><b>All <code>modo-eval</code> commands and protocol versions</b></summary>

```bash
pip install "modo-sim[train,bench]"                                # canonical numbers need the pinned MuJoCo of [bench] (Python 3.11+)
python -m modo_sim.bench.check --world-model my_wm:MyWorldModel     # shapes, units, angles, batch parity, determinism, action response
modo-eval list                                                      # tasks, tracks and world-model forms
modo-eval --world-model my_wm:MyWorldModel                          # quick run, a few minutes on CPU
modo-eval --world-model hf://owner/repo/wm.pt@<commit>             # a checkpoint from the Hugging Face Hub
modo-eval --world-model my_wm:MyWorldModel --track mixed --dry-run  # policies, start states and a time estimate, no run
modo-eval --world-model my_wm:MyWorldModel --track mixed --estimate  # time a short pilot of every policy, print the run time
modo-eval --world-model my_wm:MyWorldModel --track mixed            # 10 policies, 30 start states
modo-eval --world-model my_wm:MyWorldModel --env-id ModoPushL-v0  # Push-L (or ModoPushTPosts-v0), planner pool
modo-eval --world-model my_wm:MyWorldModel --track mixed --shift slippery  # physics shifted, your model unchanged
modo-eval verify results.json                                      # recompute a result file's summary and check it
```

`modo-eval` downloads the policy kit from [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit), runs the policies in physics and in your model, lists the policy pairs your model puts in the wrong order, and prints a link to submit your scores. Try `--world-model kit` (the reference world model) first. `benchmarks/fidelity.py` gives full control over policies, tasks and start states.

**Protocol versions.** The default is **Fidelity Protocol 1.0**: each policy is kept in step with its physics episode when imagination begins (the v0.2 rollouts), and Spearman is also reported without the trivial `random` and `hold` policies ("core"). Release 0.8.1 and older used v0.1 (`--protocol matched`), which restarts each policy when imagination begins; scores from different protocols are not comparable. The leaderboard's first table uses Protocol 1.0; older tables are kept as "legacy".

</details>

## What we found

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/rank-vs-verdict-dark.png">
  <img alt="Left: true and imagined score of ten Push-T policies, nearly in the same order. Right: 80 episodes of the scripted planner, where physics and the world model often disagree on pass or fail" src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/rank-vs-verdict-light.png" width="100%">
</picture>

- **Rankings right.** On 80 locked test start states the best world model ranks the eight non-trivial Push-T policies with Spearman 0.83 to 0.86 (0.92 to 0.93 with the `random` and `hold` anchors; Protocol 1.0, three training seeds).
- **Verdicts wrong.** It agrees with physics on single pass or fail episodes with Cohen's kappa only 0.18 to 0.28, failing 61% to 70% of true successes. Part of this is a floor no evaluator can beat: in half of the start states we checked, a sub-millimetre nudge of the block changes whether the planner succeeds.
- **Imagined training works, mostly.** A Diffusion Policy trained only on trajectories imagined by the world model succeeds on 81% of unseen MuJoCo seeds, against 86% from real demos (one run each). Its action labels come from the scripted expert, which plans on a MuJoCo copy synced to each imagined state, so the teacher still uses physics.

**Leaderboard** (Protocol 1.0, mixed pool of 10 policies, 80 development start states; [full leaderboard](https://clickpclick.github.io/modo-website/benchmark/leaderboard/), [submit yours](https://clickpclick.github.io/modo-website/benchmark/submit/)):

| World model | Spearman, core ↑ | Spearman, all ↑ | Verdict kappa ↑ | False-fail rate ↓ |
| --- | --- | --- | --- | --- |
| Physics oracle, true velocities (exact ceiling) | 1.00 | 1.00 | 0.95 | 0.04 |
| Physics oracle, finite-difference velocities (fair ceiling for pose-predicting models) | 0.93 | 0.96 | 0.40 | 0.60 |
| World Model v0, GPU, large dynamics (256 wide), random + 20% expert data (3 seeds) | 0.94 ± 0.04 | 0.97 ± 0.02 | 0.22 ± 0.04 | 0.69 ± 0.04 |
| World Model v0, GPU, large dynamics (256 wide), random data only (2 seeds) | 0.83 ± 0.03 | 0.92 ± 0.02 | 0.05 ± 0.06 | 0.94 ± 0.03 |
| World Model v0 from the Fidelity Kit (`world_model/wm.pt`, small dynamics, random data) | 0.81 | 0.89 | 0.02 | 0.97 |

Every number comes from a run file in [research/results](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/results/); its [index](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/results/README.md) names the file and the run.

<details><summary><b>All results</b></summary>

| What | Result |
| --- | --- |
| Best learned world model (Push-T, 10 policies from two families) | Spearman 0.98 ± 0.01, MMRV 0.010 ± 0.005 against MuJoCo, over three training seeds (30 start states); 0.97 ± 0.03 on 80 start states |
| Rankings right, verdicts wrong (Push-T mixed pool, Protocol 1.0, 80 start states) | the best world model ranks policies with Spearman 0.97 ± 0.02 but agrees with physics on single pass/fail episodes with Cohen's kappa only 0.22 ± 0.04, failing 69% of true successes; the physics oracle reaches kappa 0.95 with true velocities and 0.40 with the finite-difference velocities a pose-predicting model can give |
| The same on locked test start states (three training seeds) | Spearman 0.92, 0.92 and 0.93 (0.83, 0.83 and 0.86 on the 8-policy core pool without `random` and `hold`); kappa 0.28, 0.24 and 0.18, failing 64%, 61% and 70% of true successes. Use these models to rank policies, not to judge single episodes |
| Harder contact (Push-T with posts, 80 start states) | best world model 0.84 [0.52, 0.95], physics oracle 0.95 [0.75, 0.99] |
| Grasping (`ModoPickPlace-v1`, success rate, 80 start states, three training seeds per model) | models with 20% expert data: Spearman 0.95 to 1.00; models trained on random play only: 0.28 to 0.33, because they almost never imagine a successful place |
| Replay of public real Push-T recordings (held-out episodes; not a live robot test) | Modo's physics predicts the T 1 s ahead to 1.1 cm (0.50 cm with fitted friction, run 62); World Model v0 to 3.0 cm |
| Policy trained on world-model-imagined trajectories, physics-informed expert labels (**one run each**) | 81% success on unseen MuJoCo seeds, against 86% from real demos (100 evaluation episodes each, standard error about 4 points) |
| Diffusion Policy baseline (Push-T) | 92% success, 0.95 final coverage on 100 unseen seeds |
| Speed (one CPU core; machine-specific) | 3,455 steps/s without images and 35 steps/s with 128 x 128 images on a GitHub runner (AMD EPYC 7763; [record](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/results/perf/perf_github_runner_gha51953752935.json)); about 5,700 and 60 on the development machine (not recorded). Measure your own with `python benchmarks/perf.py --out perf.json`; `benchmarks/fidelity.py --profile` records where a benchmark run spends its time |

The "rankings right, verdicts wrong" rows use Protocol 1.0; the other Fidelity Benchmark rows use protocol v0.1. `±` is the spread over world-model training seeds; brackets are 95% intervals over start states. Every number comes from a file in [`research/results/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/results/), and [`research/results/README.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/results/README.md) names the file and the run. More: [Benchmark results](https://clickpclick.github.io/modo-website/benchmark/results/), [World Model v0](https://clickpclick.github.io/modo-website/world-model/), [Baselines](https://clickpclick.github.io/modo-website/baselines/).

</details>

## Tasks

Every task is read from its own MuJoCo model and solved by its scripted expert ([see them all in 3D](https://clickpclick.github.io/modo-website/gallery/)).

<table>
<tr>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoPushT-v0.webp" width="100%" alt="Push-T: the scripted expert solving ModoPushT-v0"></a><br><b>Push-T</b><br><code>ModoPushT-v0</code><br><sub>Push a T-shaped block onto the target</sub></td>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoPushL-v0.webp" width="100%" alt="Push-L: the scripted expert solving ModoPushL-v0"></a><br><b>Push-L</b><br><code>ModoPushL-v0</code><br><sub>The same with an L-shaped block</sub></td>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoPushTPosts-v0.webp" width="100%" alt="Push-T with posts: the scripted expert solving ModoPushTPosts-v0"></a><br><b>Push-T with posts</b><br><code>ModoPushTPosts-v0</code><br><sub>Push-T between four fixed posts (harder contact)</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoPushU-v0.webp" width="100%" alt="Push-U: the scripted expert solving ModoPushU-v0"></a><br><b>Push-U</b><br><code>ModoPushU-v0</code><br><sub>The same with a U-shaped block (concave, pocket contacts)</sub></td>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoPushTContact-v0.webp" width="100%" alt="Push-T, contact-rich: the scripted expert solving ModoPushTContact-v0"></a><br><b>Push-T, contact-rich</b><br><code>ModoPushTContact-v0</code><br><sub>Push-T with elliptic friction cones and torsional friction</sub></td>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoPushTGoal-v0.webp" width="100%" alt="Push-T, random goal: the scripted expert solving ModoPushTGoal-v0"></a><br><b>Push-T, random goal</b><br><code>ModoPushTGoal-v0</code><br><sub>Push-T with a random target pose at every reset</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoArmPushT-v0.webp" width="100%" alt="Arm Push-T: the scripted expert solving ModoArmPushT-v0"></a><br><b>Arm Push-T</b> <sup>experimental</sup><br><code>ModoArmPushT-v0</code><br><sub>Push-T driven by an SO-ARM100 arm</sub></td>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoPushShape-v0.webp" width="100%" alt="Push any shape: the scripted expert solving ModoPushShape-v0"></a><br><b>Push any shape</b> <sup>experimental</sup><br><code>ModoPushShape-v0</code><br><sub>Push a generated polyomino block (4 to 6 cells, one shape per <code>shape_seed</code>)</sub></td>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoInsert-v0.webp" width="100%" alt="Peg insertion: the scripted expert solving ModoInsert-v0"></a><br><b>Peg insertion</b> <sup>experimental</sup><br><code>ModoInsert-v0</code><br><sub>Planar peg insertion: push the T's stem into a tight slot</sub></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoPushTwo-v0.webp" width="100%" alt="Push two Ts: the scripted expert solving ModoPushTwo-v0"></a><br><b>Push two Ts</b> <sup>experimental</sup><br><code>ModoPushTwo-v0</code><br><sub>Push two T blocks onto two targets (multi-object contact)</sub></td>
<td align="center" width="33%"><a href="https://clickpclick.github.io/modo-website/gallery/"><img src="https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/readme/tasks/ModoPickPlace-v1.webp" width="100%" alt="Pick and place: the scripted expert solving ModoPickPlace-v1"></a><br><b>Pick and place</b><br><code>ModoPickPlace-v1</code><br><sub>Lift a cube onto a platform and let go</sub></td>
</tr>
</table>

<details><summary><b>Task table: ids, goals and action sizes</b></summary>

| Task | Goal | Action |
| --- | --- | --- |
| `ModoPushT-v0` | Push a T-shaped block onto the target | 2 numbers: move the pusher by up to 2 cm |
| `ModoPushL-v0` | The same with an L-shaped block | 2 |
| `ModoPushTPosts-v0` | Push-T between four fixed posts (harder contact) | 2 |
| `ModoPushU-v0` | The same with a U-shaped block (concave, pocket contacts) | 2 |
| `ModoPushTContact-v0` | Push-T with elliptic friction cones and torsional friction | 2 |
| `ModoPushTGoal-v0` | Push-T with a random target pose at every reset | 2 |
| `ModoArmPushT-v0` | [EXPERIMENTAL] Push-T driven by an SO-ARM100 arm | 2 |
| `ModoPushShape-v0` | [EXPERIMENTAL] Push a generated polyomino block (4 to 6 cells, one shape per `shape_seed`) | 2 |
| `ModoInsert-v0` | [EXPERIMENTAL] Planar peg insertion: push the T's stem into a tight slot | 2 |
| `ModoPushTwo-v0` | [EXPERIMENTAL] Push two T blocks onto two targets (multi-object contact) | 2 |
| `ModoPickPlace-v1` | Lift a cube onto a platform and let go | 4: move the hand in x, y, z and open or close the gripper |

`ModoPickPlace-v0` stays registered only to reproduce 0.8.0 results; use `v1`. More: [Get started](https://clickpclick.github.io/modo-website/getting-started/) and [Tasks](https://clickpclick.github.io/modo-website/tasks/).

</details>

## Works with

| | |
| --- | --- |
| [Gymnasium](https://gymnasium.farama.org/environments/third_party_environments/) | Standard `gym.make` environments; Modo is on Gymnasium's third-party environments page |
| [Hugging Face Hub](https://huggingface.co/clickpclick) | Datasets, world models and the policy kit; `modo-eval --world-model hf://owner/repo/wm.pt@<commit>` scores a checkpoint straight from the Hub |
| [LeRobot](https://github.com/huggingface/lerobot) | Expert data in LeRobot format, an [EnvHub environment](https://huggingface.co/spaces/clickpclick/modo-pusht-env) and [`examples/evaluate_lerobot_policy.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/examples/evaluate_lerobot_policy.py) |
| [Minari](https://minari.farama.org) | [`scripts/export_minari.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/scripts/export_minari.py) turns Modo episodes into an offline-RL dataset |
| JAX or PyTorch | The world-model API is NumPy in and out; [`examples/jax_world_model.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/examples/jax_world_model.py) is a complete Flax template |
| GitHub Actions | [`CLICKPCLICK/modo-sim/action`](https://github.com/CLICKPCLICK/modo-sim/blob/main/action/README.md) scores your world model on every pull request |

<details><summary><b>How to read the scores</b></summary>

| Number | What it says | Good value |
| --- | --- | --- |
| **Spearman** | Does the model put the policies in the same order as physics? | 1.0 = same order |
| **MMRV** | How much true score the model's worst mistake costs, averaged over policies (from SIMPLER) | 0 = no pair out of order |
| **Mean gap** | How far imagined scores are from true scores on average | 0 |
| **Oracle row** | What exact physics scores in the same pipeline: the best any model can expect | Read every score against it |

Example with **made-up** scores: physics gives policies A, B, C 0.90, 0.80, 0.79; the model gives 0.90, 0.78, 0.81. It swaps B and C, so Spearman drops to 0.5, but B and C are only 0.01 apart, so MMRV stays at about 0.007. A swap of nearly equal policies matters little.

**Look beyond the ranking.** A model can order policies well and still misjudge single episodes, or score one family of policies too high and another too low. Compare imagined and true scores policy by policy:

```bash
python benchmarks/plot_fidelity_scatter.py fid_*.json --out scatter.png
```

Or, for one result file, true and imagined bars per policy sorted by true score:

```bash
python benchmarks/plot_policy_scores.py fid_mymodel.json --out policy_scores.png
```

![Imagined vs true coverage per policy on six Modo tracks](https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/fidelity_scatter.png)

Points below the line are policies the model under-rates. On Push-T, a model trained only on random play under-rates the scripted planner; adding expert data moves it back towards the line.

</details>

<details><summary><b>The idea in one minute</b></summary>

A **world model** is a learned simulator: give it the current camera frames and an action, and it predicts what happens next. People want to use world models to test robot policies cheaply, for example "which of my ten checkpoints is best?", without running a real robot each time.

That only works if the world model **judges policies correctly**. Modo checks this where the right answer is known exactly, because the task runs in MuJoCo physics:


Two references frame every result. The **physics oracle** runs exact physics through the same pipeline, which shows how well any model could do. The **frozen world**, where the block never moves, shows how badly a useless model scores.

**What a Modo result shows, and what it does not.** MuJoCo is the reference, not reality: a good score means the world model ranks policies like this planar simulator does. Current world models rank policies well but call single episodes wrongly (kappa 0.18 to 0.28 on the locked test states), so use them to choose between policies, not to certify one rollout. The scored models must predict a planar pose (video models need a pose reader), the policy pool has two non-trivial families, and the real-data track is an offline dynamics replay, not a real-robot ranking test. Details: [What the benchmark shows](https://github.com/CLICKPCLICK/modo-sim/blob/main/docs/benchmark/scope.md). Outside data and models, with their licences: [DATA_PROVENANCE.md](https://github.com/CLICKPCLICK/modo-sim/blob/main/DATA_PROVENANCE.md). Every real source and what it can show: [Real sources at a glance](https://github.com/CLICKPCLICK/modo-sim/blob/main/docs/benchmark/real.md#every-real-source-at-a-glance).

</details>

<details><summary><b>Who it is for</b></summary>

| You are | Start here |
| --- | --- |
| **Bringing your own world model** | The [15-minute CPU tutorial](https://github.com/CLICKPCLICK/modo-sim/blob/main/docs/tutorials/score-your-world-model.md) ([notebook](https://github.com/CLICKPCLICK/modo-sim/blob/main/notebooks/modo_tutorial_score_your_world_model.ipynb)): wrap, check, score, save and verify a result file |
| **A student** learning robot learning or world models | [Quickstart](#quickstart-5-minutes) ([हिंदी में](https://github.com/CLICKPCLICK/modo-sim/blob/main/docs/hi/quickstart.md)), then the [Colab notebook](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/research/notebooks/colab_quickstart.ipynb) and the [exercises](#exercises-for-students) |
| **A researcher** with a world model | [Score your own world model](#score-your-own-world-model): two methods to write, one command to run |
| **A researcher** training policies | Gymnasium tasks, scripted experts, datasets on Hugging Face, [LeRobot](https://clickpclick.github.io/modo-website/datasets/) support |
| **A contributor** | [CONTRIBUTING.md](https://github.com/CLICKPCLICK/modo-sim/blob/main/CONTRIBUTING.md) and the [good first issues](https://github.com/CLICKPCLICK/modo-sim/labels/good%20first%20issue) |

</details>

<details><summary><b>Install from source, Windows, headless Linux</b></summary>

```bash
pip install modo-sim               # add "modo-sim[train]" for world models and policies, "[train,bench]" for canonical benchmark numbers
```

MuJoCo is free and open source and comes with this install; there is no licence key or extra setup. The `bench` extra pins MuJoCo 4.2.0, because contact outcomes differ between MuJoCo builds; it needs Python 3.11 or newer. Python 3.10 can install and use the package, but its numbers are not canonical benchmark numbers. Python 3.10 or newer, Linux, macOS or Windows ([Windows notes](https://clickpclick.github.io/modo-website/windows/)). On a headless Linux machine set `MUJOCO_GL=egl` before rendering (and install the EGL library if it is missing, for example `sudo apt-get install libegl1` on Ubuntu).

Modo is listed on Gymnasium's [third-party environments page](https://gymnasium.farama.org/environments/third_party_environments/).

From source, for development:

```bash
git clone https://github.com/CLICKPCLICK/modo-sim.git && cd modo-sim
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,train,bench]"   # drop bench on Python 3.10
pytest
```

</details>

<details><summary><b>Models and datasets on Hugging Face</b></summary>

| | Hugging Face |
| --- | --- |
| Fidelity kit: 10 Diffusion Policy checkpoints and the reference world model | [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit) |
| Diffusion Policy for Push-T | [`clickpclick/modo-pusht-diffusion`](https://huggingface.co/clickpclick/modo-pusht-diffusion) |
| World models for Push-T with posts | [`clickpclick/modo-posts-world-models`](https://huggingface.co/clickpclick/modo-posts-world-models) |
| Push-T random-interaction and expert data | [`clickpclick/modo-pusht`](https://huggingface.co/datasets/clickpclick/modo-pusht) |
| Push-T expert data in LeRobot format (state, pixels) | [`modo-pusht-expert-lerobot`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot), [`modo-pusht-expert-lerobot-pixels`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot-pixels) |
| Push-L and Push-T with posts data | [`clickpclick/modo-pushl`](https://huggingface.co/datasets/clickpclick/modo-pushl), [`clickpclick/modo-pusht-posts`](https://huggingface.co/datasets/clickpclick/modo-pusht-posts) |
| LeRobot EnvHub environment | [`clickpclick/modo-pusht-env`](https://huggingface.co/spaces/clickpclick/modo-pusht-env) |

</details>


<details><summary><b>Repository layout</b></summary>

| Folder | What is in it |
| --- | --- |
| [`modo_sim/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/modo_sim/) | The package (`pip install modo-sim`): tasks, MuJoCo physics, scripted experts, World Model v0, the Fidelity Benchmark and `modo-eval` |
| [`benchmarks/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/benchmarks/) | Scripts that score world models, analyses of the results, and the [leaderboard](https://github.com/CLICKPCLICK/modo-sim/blob/main/benchmarks/LEADERBOARD.md) |
| [`training/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/training/) | Collect data and train policies (PPO, behaviour cloning, Diffusion Policy) and world models |
| [`examples/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/examples/) | Short examples: a rollout, and a policy trained on demos imagined in a world model |
| [`scripts/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/scripts/) | Tools: LeRobot export, 3D Gaussian Splatting scenes, real-to-sim on public robot data, result summaries |
| [`research/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/) | The research record: [`results/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/results/) (raw output of every run, grouped by task; [index](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/results/README.md)), [`notebooks/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/notebooks/) (the exact notebook of every run; [index](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/notebooks/README.md)), [`paper/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/paper/) (the technical report) and fitted 3D scenes |
| [`cards/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/cards/) | Hugging Face cards for the published datasets, models and policy kit |
| [`docs/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/docs/) | Documentation; the same pages make up the [website](https://clickpclick.github.io/modo-website/) (built from [modo-website](https://github.com/CLICKPCLICK/modo-website)) |
| [`tests/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/tests/) | Test suite, run on Python 3.10 to 3.13 in CI |

</details>

## Exercises for students

1. **Random vs expert.** Run random actions and the expert on 20 seeds each. Report mean coverage and its spread. Why do you need many seeds?
2. **The success threshold.** Make the task with `success_coverage=0.9`. How much does the success rate change, and why is the threshold part of any result?
3. **A useless world model.** Run `modo-eval --world-model frozen`. Why is its Spearman undefined rather than zero?
4. **Read a result file.** Open a JSON in `research/results/push_t/` and find the policy whose imagined score is furthest from its true score.
5. **Your first world model.** Train one on the random-play data with `training/train_world_model.py` (about 90 minutes on a free T4) and score it with `modo-eval`.

## What Modo is not (yet)

- **Not a real-robot result.** All benchmark numbers are in simulation; the real Push-T row replays public recordings.
- **Small tasks.** Pushing in a plane and a simple two-finger gripper; the arm-driven Push-T is experimental.
- **Few seeds in places.** The policy trained in imagination rests on one run, and some tracks on two or three training seeds.
- **Young.** Fidelity Protocol 1.0 is fixed; scores from older protocols (v0.1) are not comparable with it.

## Cite

If you use Modo in research, please cite it. The DOI [10.5281/zenodo.24980992](https://doi.org/10.5281/zenodo.24980992) always points to the latest version (v0.10.0 itself: [10.5281/zenodo.25759595](https://doi.org/10.5281/zenodo.25759595)); GitHub's "Cite this repository" button uses [`CITATION.cff`](https://github.com/CLICKPCLICK/modo-sim/blob/main/CITATION.cff).

```bibtex
@software{yadav2026modo,
  author  = {Yadav, Priyanshu},
  title   = {Modo: An Open Simulator for Checking Whether Robot World Models Rank Policies Like Physics},
  year    = {2026},
  version = {0.10.0},
  url     = {https://github.com/CLICKPCLICK/modo-sim},
  doi     = {10.5281/zenodo.24980992}
}
```

## Contribute

New contributors are welcome, including first-time open-source contributors.

| | |
| --- | --- |
| How to contribute | [CONTRIBUTING.md](https://github.com/CLICKPCLICK/modo-sim/blob/main/CONTRIBUTING.md): set-up, checks, pull requests; start with a [good first issue](https://github.com/CLICKPCLICK/modo-sim/labels/good%20first%20issue) |
| Questions, ideas, your world model's scores | [Discussions](https://github.com/CLICKPCLICK/modo-sim/discussions) |
| Bugs and concrete tasks | [Issues](https://github.com/CLICKPCLICK/modo-sim/issues) |
| Code of conduct | [CODE_OF_CONDUCT.md](https://github.com/CLICKPCLICK/modo-sim/blob/main/CODE_OF_CONDUCT.md) |
| Security problems (report privately) | [SECURITY.md](https://github.com/CLICKPCLICK/modo-sim/blob/main/SECURITY.md) |
| Private feedback | [Contact form](https://clickpclick.github.io/modo-website/community/#feedback-and-contact) |

## License

Copyright 2026 Priyanshu Yadav. Licensed under the Apache License 2.0; see [LICENSE](https://github.com/CLICKPCLICK/modo-sim/blob/main/LICENSE) and [NOTICE](https://github.com/CLICKPCLICK/modo-sim/blob/main/NOTICE). Forks must keep the copyright notices and must not present themselves as the official Modo project. The [changelog](https://clickpclick.github.io/modo-website/changelog/) lists every release.
