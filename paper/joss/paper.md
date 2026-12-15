---
title: 'Modo: an open simulator and benchmark for checking whether robot world models rank policies like physics'
tags:
  - Python
  - robotics
  - world models
  - reinforcement learning
  - simulation
  - benchmark
authors:
  - name: Priyanshu Yadav
    affiliation: 1
affiliations:
  - name: Department of Artificial Intelligence and Data Science, Arya College of Engineering and I.T., Jaipur, India
    index: 1
date: 15 December 2026
bibliography: paper.bib
---

# Summary

Learned world models are increasingly used to evaluate robot policies: instead of running every
policy on a robot, each one is rolled out inside a model of the world and the policies are ranked by
how well they do there [@quevedo2026worldgym; @li2025worldeval]. Whether such a ranking can be
trusted is usually checked against a small number of real trials, which leaves little room to find
out when and why a world model ranks policies wrongly.

Modo (`modo-sim`) is a Python package that makes this question cheap to study. It provides planar
pushing tasks simulated in MuJoCo [@todorov2012mujoco] behind the Gymnasium API
[@towers2024gymnasium], datasets, policies and learned world models for them, and the **Modo
Fidelity Benchmark**, which runs every policy once in physics and once inside a world model from
identical start states and compares the two rankings. Because the physics is exact and can be
queried without limit, every disagreement can be traced to physical quantities such as the position
error of the pushed block in centimetres.

# Statement of need

Researchers building world models for robot learning need a setting where the ground truth is known,
experiments are fast, and results are comparable between groups. Existing robot-learning libraries
such as LeRobot [@lerobot] focus on training and deploying policies, and simulated evaluation suites
such as SIMPLER [@li2024simpler] compare simulators with real robots for a fixed set of policies.
Modo instead targets the world model itself: it gives a common interface that any world model can
implement, a fixed public pool of policies, reference models that bound the score from above and
below, and metrics for ranking agreement. It runs on a laptop CPU or a free cloud GPU, so students and
small groups can reproduce every number.

# Functionality

- **Tasks.** `ModoPushT-v0` (push a T-shaped block onto a target), `ModoPushL-v0` (an L-shaped block)
  and `ModoPushTPosts-v0` (Push-T with four fixed posts that the block slides along or gets stuck on).
  All three pass Gymnasium's `check_env`, support position and delta actions, and return an 11-D
  state and optional 128 x 128 images. The step rate is about 5,700 steps per second headless and about
  60 with images on one CPU core.
- **Data and baselines.** Scripted experts, dataset generators and public datasets on the Hugging Face
  Hub; a Diffusion Policy baseline [@chi2023diffusion] that reaches 92% success on 100 unseen Push-T
  start states.
- **World Model v0.** An image autoencoder, a state probe and residual latent dynamics in PyTorch
  [@paszke2019pytorch], with CPU and GPU training recipes and released checkpoints.
- **Fidelity Benchmark.** `benchmarks/fidelity.py` scores any world model that implements two methods,
  `reset(frames, actions)` and `step(action)`, against MuJoCo. It reports Spearman rank correlation,
  the mean maximum rank violation (MMRV) of @li2024simpler and the mean coverage gap, with a physics
  oracle and a frozen world as upper and lower references. Physics and imagination execute exactly the
  same commands, so the oracle reproduces ground truth. `benchmarks/check_world_model.py` checks a new
  model's shapes, units and speed in seconds before a long run. Tracks, a leaderboard and a submission
  form are on the project website.
- **Real-data check.** Scripts that calibrate the camera of the public real Push-T dataset of
  @chi2023diffusion, track the real block, replay the recorded pusher motion in Modo's physics and in a
  world model, and build an image twin of the real camera for sim-to-real tests.

# Example

```python
import gymnasium as gym
import modo_sim  # registers the environments

env = gym.make("ModoPushT-v0", obs_mode="rgb_state")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

```bash
python benchmarks/check_world_model.py --world-model my_package.my_module:MyWorldModel
python benchmarks/fidelity.py --world-model my_package.my_module:MyWorldModel \
    --policies dp_pusht_state_step*.pt --seeds 50
```

# Research use

With Modo, World Model v0 trained with a mixture of random and expert data ranks a pool of ten
policies from two families with Spearman 0.98 ± 0.01 against MuJoCo over three training seeds, while
the same model trained on random data alone under-rates one policy family. A Diffusion Policy trained
only on demonstrations imagined by the world model succeeds on 81% of unseen MuJoCo start states,
against 86% when trained on real demonstrations. On the posts task the best world model reaches
Spearman 0.73 against 0.92 for the physics oracle. On held-out episodes of the real Push-T dataset,
Modo's physics predicts the real block one second ahead to 1.1 cm (0.45 cm after fitting its friction
parameters) and World Model v0 to 3.0 cm. All experiments were run on free compute, and every result
file and notebook is in the repository.

# Acknowledgements

The author thanks Yogender for providing essential development resources that enabled the inception
of this project.

# References
