---
license: apache-2.0
tags:
  - robotics
  - world-models
  - mujoco
  - push-t
library_name: pytorch
datasets:
  - clickpclick/modo-pusht-posts
---

# Modo World Model v0 for ModoPushTPosts-v0 (Push-T with posts)

World models for the third Modo task, `ModoPushTPosts-v0`: Push-T with four fixed posts that the T-block slides and pivots against. Each folder holds one model trained with the GPU recipe of the Modo Push-L models (2.4M-parameter autoencoder trained from scratch on posts frames for 20k steps, then a 1.4M-parameter FiLM latent dynamics model and state probe for 30k steps, batch 64).

| Folder | Training data (2,500 episodes) | Training seed |
| --- | --- | --- |
| `posts_random_s0` | random interaction only | 0 |
| `posts_mix20_s0` | 2,000 random + 500 scripted-expert episodes | 0 |
| `posts_random_s1` | random interaction only | 1 |
| `posts_mix20_s1` | 2,000 random + 500 scripted-expert episodes | 1 |

Each folder contains `wm.pt` (world model), `wm_ae.pt` (autoencoder only), `wm_eval.json` (held-out multi-step errors) and `train.log`.

## Use

```python
from huggingface_hub import hf_hub_download
from modo_sim.neural.world_model import ModoWorldModel

wm = ModoWorldModel.load(hf_hub_download("clickpclick/modo-posts-world-models", "posts_random_s0/wm.pt"))
```

Score it with the Modo Fidelity Benchmark:

```bash
python benchmarks/fidelity.py --env-id ModoPushTPosts-v0 --world-model posts_random_s0/wm.pt --expert-eps 0 0.25 0.5
```

Seed 0 was trained in Kaggle run 26b (`research/notebooks/runs/kaggle_run26b_posts_gpu_world_models_upload.ipynb`), seed 1 in Kaggle run 27 (`research/notebooks/runs/kaggle_run27_posts_policy_and_seed1_gpu.ipynb`). Code, results and the benchmark: https://github.com/CLICKPCLICK/modo-sim

## Citation

Priyanshu Yadav. *Modo: An Open Simulator for Checking Whether Robot World Models Rank Policies Like Physics.* Technical report, 2026. DOI: 10.5281/zenodo.25065102
