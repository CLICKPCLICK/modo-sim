---
license: apache-2.0
task_categories:
  - robotics
tags:
  - mujoco
  - manipulation
  - push-t
  - world-models
size_categories:
  - 100K<n<1M
---

# Modo Push-L (ModoPushL-v0)

Episodes from **ModoPushL-v0**, the second task of [Modo](https://github.com/CLICKPCLICK/modo-sim): push an L-shaped block onto a target pose with a planar pusher, in MuJoCo, at 50 Hz. The L is made of the same two boxes as the Push-T block (same area), with the short arm moved to one end.

| Folder | Episodes | Policy | Notes |
| --- | --- | --- | --- |
| `pushl_expert/` | 600 (seeds 0 to 599) | scripted expert (`PushTExpert`) | 593 reach 95% coverage within 300 steps |
| `pushl_random/` | 400 (seeds 0 to 399) | uniform random delta actions, 200 steps | used to train World Model v0 |

Each episode stores 128×128 RGB frames, the 11-D state, the actions (delta, 1.0 = 2 cm) and the per-step coverage, in the same format as [`clickpclick/modo-pusht`](https://huggingface.co/datasets/clickpclick/modo-pusht). `metadata.json` in each folder lists every episode.

Regenerate locally (deterministic per seed):

```bash
pip install "modo-sim @ git+https://github.com/CLICKPCLICK/modo-sim"
python training/generate_dataset.py --env-id ModoPushL-v0 --policy expert --episodes 600 --out data/pushl_expert
python training/generate_dataset.py --env-id ModoPushL-v0 --policy random --episodes 400 --out data/pushl_random
```

Results on this task (Diffusion Policy, World Model v0, Fidelity Benchmark) are in the Modo README, section "Second task".

Created by Priyanshu Yadav. Citation: DOI 10.5281/zenodo.25065102.
