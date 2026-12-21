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

# Modo Push-T with posts (ModoPushTPosts-v0)

Episodes from **ModoPushTPosts-v0**, the third task of [Modo](https://github.com/CLICKPCLICK/modo-sim): Push-T with four fixed posts (radius 2 cm) that the block can slide and pivot against, in MuJoCo at 50 Hz.

| Folder | Episodes | Policy | Notes |
| --- | --- | --- | --- |
| `posts_expert/` | 600 (seeds 0 to 599) | scripted expert (`PushTExpert`), 300 steps max | success rate 0.57 |
| `posts_random/` | 2,500 (seeds 0 to 2,499) | scripted random pushes, 200 steps | world-model training data, no successes |

Each episode stores 128×128 RGB frames, the 11-D state, the actions (delta, 1.0 = 2 cm) and the per-step coverage, in the same format as [`clickpclick/modo-pusht`](https://huggingface.co/datasets/clickpclick/modo-pusht). Generated on Kaggle (run 25) with modo-sim 0.5.0 and MuJoCo 4.1.0.

Regenerate locally (deterministic per seed):

```bash
pip install "modo-sim @ git+https://github.com/CLICKPCLICK/modo-sim"
python training/generate_dataset.py --env-id ModoPushTPosts-v0 --policy expert --episodes 600 --out data/posts_expert
python training/generate_dataset.py --env-id ModoPushTPosts-v0 --policy random --episodes 2500 --out data/posts_random
```

Created by Priyanshu Yadav. Code and results: https://github.com/CLICKPCLICK/modo-sim
