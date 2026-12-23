# Modo (`modo-sim`)

[![Tests](https://github.com/CLICKPCLICK/modo-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/CLICKPCLICK/modo-sim/actions/workflows/tests.yml) [![codecov](https://codecov.io/gh/CLICKPCLICK/modo-sim/graph/badge.svg)](https://codecov.io/gh/CLICKPCLICK/modo-sim) [![PyPI](https://img.shields.io/pypi/v/modo-sim)](https://pypi.org/project/modo-sim/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24980992.svg)](https://doi.org/10.5281/zenodo.24980992) [![Demo on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-world%20model%20vs%20physics-yellow)](https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/research/notebooks/colab_quickstart.ipynb)

**Does a learned world model rank robot policies the way physics does?** Modo is a free, open-source MuJoCo simulator for robot learning that answers this question. It ships three pushing tasks and a pick-and-place task behind a standard Gymnasium API, learned world models for each, and the **Modo Fidelity Benchmark**: run the same policies in real physics and inside a world model, and check whether the world model puts them in the same order.

**[Website and docs](https://clickpclick.github.io/modo-website/)** · **[Explore the results](https://clickpclick.github.io/modo-website/explore/)** · **[Live demo](https://huggingface.co/spaces/clickpclick/modo-world-model-vs-physics)** · **[Leaderboard](https://clickpclick.github.io/modo-website/benchmark/leaderboard/)** · **[Submit a result](https://clickpclick.github.io/modo-website/benchmark/submit/)** · **[Colab quickstart](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/research/notebooks/colab_quickstart.ipynb)** · **[Push-L Colab](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/research/notebooks/colab_quickstart_pushl.ipynb)**

![Modo's three tasks: Push-T, Push-L and Push-T with posts](docs/assets/modo_three_tasks.gif)

Created and maintained by **Priyanshu Yadav** ([@CLICKPCLICK](https://github.com/CLICKPCLICK)).

## Results at a glance

| What | Result |
| --- | --- |
| Tasks | `ModoPushT-v0`, `ModoPushL-v0`, `ModoPushTPosts-v0` and the grasping task `ModoPickPlace-v1` (`v0` kept for 0.8.0 results); Gymnasium `check_env` passes for all of them |
| Best learned world model (Push-T, mixed-family track) | Spearman 0.98 ± 0.01, MMRV 0.010 ± 0.005 against MuJoCo, over three training seeds (30 start states); 0.97 ± 0.03 on 80 start states |
| Harder contact (Push-T with posts, 80 start states) | the best world model ranks policies with Spearman 0.84 [0.52, 0.95], against 0.95 [0.75, 0.99] for the physics oracle |
| Grasping (`ModoPickPlace-v1`, success rate, 80 start states, one seed per model) | world models with 20% expert data rank 8 policies with Spearman 0.95 to 0.96; a model trained on random play only reaches 0.28, because it almost never imagines a successful place (3 of 640 rollouts) |
| Real robot data (real Push-T, held-out episodes) | Modo's physics predicts the T 1 s ahead to 1.1 cm (0.45 cm with fitted friction); World Model v0 to 3.0 cm; a pose network trained only on simulated images of the real camera (with the real arm cut into them) reads the real T to 0.8 cm, and to 1.4 cm when the arm partly hides it |
| Training a policy inside the world model | a Diffusion Policy trained only on imagined demos succeeds on 81% of unseen MuJoCo seeds, vs 86% from real demos |
| Diffusion Policy baseline (Push-T) | 92% success, 0.95 final coverage on 100 unseen seeds |
| Speed (one CPU core) | about 5,700 steps/s headless, about 60 steps/s with 128 x 128 images |

Every number above comes from a file in [`research/results/`](research/results/); [`research/results/README.md`](research/results/README.md) says which file and which run.

Everything was trained on free compute: a laptop CPU and free Kaggle and Colab GPUs. Full numbers and how they were measured: [Benchmark results](https://clickpclick.github.io/modo-website/benchmark/results/), [World Model v0](https://clickpclick.github.io/modo-website/world-model/), [Baselines](https://clickpclick.github.io/modo-website/baselines/).

## Install

```bash
pip install modo-sim               # add "modo-sim[train]" for the training examples
# MuJoCo is free and open source and comes with this install; no license key or extra setup.
```

From source, for development:

```bash
git clone https://github.com/CLICKPCLICK/modo-sim.git && cd modo-sim
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,train]"
pytest
```

## Quickstart

```python
import gymnasium as gym
import modo_sim  # registers ModoPushT-v0, ModoPushL-v0, ModoPushTPosts-v0, ModoPickPlace-v0

env = gym.make("ModoPushT-v0", obs_mode="state")      # or "rgb_state" for 128x128 images
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["coverage"], info["iou"], info["is_success"])
env.close()
```

```bash
python examples/demo_rollout.py --eval 20          # FPS, a GIF of a solved episode, expert success rate
python training/train_ppo.py --timesteps 100000     # any Gymnasium RL library works unchanged
```

More: [Get started](https://clickpclick.github.io/modo-website/getting-started/) (vectorised environments, headless rendering) and [Tasks](https://clickpclick.github.io/modo-website/tasks/).

## Score your own world model

```bash
pip install "modo-sim[train]"
modo-eval --world-model my_package.my_world_model:MyWorldModel                  # quick check, a few minutes on CPU
modo-eval --world-model my_package.my_world_model:MyWorldModel --track mixed    # leaderboard track
```

`modo-eval` downloads the policy kit from [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit), checks your model against the interface ([`modo_sim/bench/world_model_api.py`](modo_sim/bench/world_model_api.py)), runs the track, says which policy pairs your model puts in the wrong order, and prints a submit link with your scores filled in. Try it with `--world-model kit` (the reference world model) first. The scripts `benchmarks/check_world_model.py` and `benchmarks/fidelity.py` still work and give full control over policies and seeds.

### How to read Spearman and MMRV

**Spearman** measures how closely the world model's policy ranking matches MuJoCo's. Higher is better, and **1.0** means the order is identical.

**MMRV** (mean maximum rank violation, as in SIMPLER) measures how much the mistakes matter. For each pair the model gets backwards, look at the gap in MuJoCo coverage. Take the largest such gap for each policy (zero if none), then average over all policies. Lower is better, and **0** means no pairs are out of order.

This example uses **made-up coverage scores** for three policies.

| Policy | MuJoCo | World model |
| --- | ---: | ---: |
| A | 0.90 | 0.90 |
| B | 0.80 | 0.78 |
| C | 0.79 | 0.81 |

The model swaps B and C, so **Spearman drops to 0.5**. But B and C are only 0.01 apart in MuJoCo. Each contributes 0.01 and A contributes zero, so **MMRV stays small** at (0 + 0.01 + 0.01) / 3 ≈ **0.0067**.

To see where a world model goes wrong, plot each policy's imagined score against its true score: `python benchmarks/plot_fidelity_scatter.py fid_*.json --out scatter.png`. Points below the line are policies the model under-rates; on Push-T a model trained on random data under-rates the scripted planner, and expert data moves it back to the line.

![Imagined vs true coverage per policy on six Modo tracks](docs/assets/fidelity_scatter.png)

Read [how the benchmark works](https://clickpclick.github.io/modo-website/benchmark/) or see the [leaderboard](benchmarks/LEADERBOARD.md) for current scores.

## Models and datasets

| | Hugging Face |
| --- | --- |
| Fidelity kit: 10 Diffusion Policy checkpoints and the reference world model | [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit) |
| Diffusion Policy for Push-T | [`clickpclick/modo-pusht-diffusion`](https://huggingface.co/clickpclick/modo-pusht-diffusion) |
| World models for Push-T with posts | [`clickpclick/modo-posts-world-models`](https://huggingface.co/clickpclick/modo-posts-world-models) |
| Push-T random-interaction and expert data | [`clickpclick/modo-pusht`](https://huggingface.co/datasets/clickpclick/modo-pusht) |
| Push-T expert data in LeRobot format (state, pixels) | [`modo-pusht-expert-lerobot`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot), [`modo-pusht-expert-lerobot-pixels`](https://huggingface.co/datasets/clickpclick/modo-pusht-expert-lerobot-pixels) |
| Push-L and Push-T with posts data | [`clickpclick/modo-pushl`](https://huggingface.co/datasets/clickpclick/modo-pushl), [`clickpclick/modo-pusht-posts`](https://huggingface.co/datasets/clickpclick/modo-pusht-posts) |
| LeRobot EnvHub environment | [`clickpclick/modo-pusht-env`](https://huggingface.co/spaces/clickpclick/modo-pusht-env) |

## Repository layout

| Folder | What is in it |
| --- | --- |
| [`modo_sim/`](modo_sim/) | The package (`pip install modo-sim`): tasks, MuJoCo physics, scripted experts, World Model v0, the Fidelity Benchmark and `modo-eval` |
| [`benchmarks/`](benchmarks/) | Scripts that score world models, analyses of the results, and the [leaderboard](benchmarks/LEADERBOARD.md) |
| [`training/`](training/) | Collect data and train policies (PPO, behaviour cloning, Diffusion Policy) and world models |
| [`examples/`](examples/) | Short examples: a rollout, and a policy trained on demos imagined in a world model |
| [`scripts/`](scripts/) | Tools: LeRobot export, 3D Gaussian Splatting scenes, real-to-sim on public robot data, result summaries |
| [`research/`](research/) | The research record: [`results/`](research/results/) (raw output of every run, grouped by task; [index](research/results/README.md)), [`notebooks/`](research/notebooks/) (the exact notebook of every run; [index](research/notebooks/README.md)), [`paper/`](research/paper/) (the technical report) and fitted 3D scenes |
| [`cards/`](cards/) | Hugging Face cards for the published datasets, models and policy kit |
| [`docs/`](docs/) | Documentation; the same pages make up the [website](https://clickpclick.github.io/modo-website/) (built from [modo-website](https://github.com/CLICKPCLICK/modo-website)) |
| [`tests/`](tests/) | Test suite, run on Python 3.10 to 3.12 in CI |

## Citation

If you use Modo in research, please cite it. The DOI [10.5281/zenodo.24980992](https://doi.org/10.5281/zenodo.24980992) always points to the latest version (v0.8.1 itself: [10.5281/zenodo.25520704](https://doi.org/10.5281/zenodo.25520704)); GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

```bibtex
@software{yadav2026modo,
  author  = {Yadav, Priyanshu},
  title   = {Modo: An Open Simulator for Checking Whether Robot World Models Rank Policies Like Physics},
  year    = {2026},
  version = {0.8.1},
  url     = {https://github.com/CLICKPCLICK/modo-sim},
  doi     = {10.5281/zenodo.24980992}
}
```

## Contributing and community

New contributors are welcome, including first-time open-source contributors.

| | |
| --- | --- |
| How to contribute | [CONTRIBUTING.md](CONTRIBUTING.md): set-up, checks, pull requests; start with a [good first issue](https://github.com/CLICKPCLICK/modo-sim/labels/good%20first%20issue) |
| Questions, ideas, your world model's scores | [Discussions](https://github.com/CLICKPCLICK/modo-sim/discussions) |
| Bugs and concrete tasks | [Issues](https://github.com/CLICKPCLICK/modo-sim/issues) |
| Code of conduct | [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) |
| Security problems (report privately) | [SECURITY.md](SECURITY.md) |
| Private feedback | [Contact form](https://clickpclick.github.io/modo-website/community/#feedback-and-contact) |

## License

Copyright 2026 Priyanshu Yadav. Licensed under the Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Forks must keep the copyright notices and must not present themselves as the official Modo project. The [changelog](https://clickpclick.github.io/modo-website/changelog/) lists every release.
