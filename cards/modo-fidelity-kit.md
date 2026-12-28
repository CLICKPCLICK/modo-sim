---
license: apache-2.0
tags:
  - robotics
  - world-models
  - benchmark
  - push-t
  - mujoco
---

# Modo Fidelity Kit (v0.1, GPU track)

The fixed policy set and the reference world model for the **Modo Fidelity Benchmark**: does a learned world model rank robot policies the way physics does?

Code, protocol and leaderboard: https://github.com/CLICKPCLICK/modo-sim (see `benchmarks/LEADERBOARD.md`).

## Contents

| Path | What it is |
| --- | --- |
| `policies/dp_pusht_state_step{10000..100000}.pt` | 10 Diffusion Policy checkpoints (state observations, position actions) taken every 10k training steps on 1,000 ModoPushT-v0 expert demos. True coverage after 150 steps ranges from 0.70 to 0.91, so they are close in quality and hard to rank. |
| `world_model/wm.pt` | Modo World Model v0 (GPU scale: 2.4M-parameter autoencoder, 1.4M-parameter FiLM latent dynamics, state probe), trained on 2,000 random-interaction episodes. The reference entry on the leaderboard. |

The two reference policies (`random` and `hold`) are built into `benchmarks/fidelity.py` and need no files.

## Use

```bash
pip install "modo-sim @ git+https://github.com/CLICKPCLICK/modo-sim"
hf download clickpclick/modo-fidelity-kit --local-dir fidelity_kit
python benchmarks/fidelity.py --world-model my_package.my_module:MyWorldModel \
    --policies fidelity_kit/policies/dp_pusht_state_step*.pt --seeds 50 --horizon 150 --gt-cache gt_cache
```

Reference results with these files (v0.1 matched-action protocol, 50 seeds):

<!-- card-table:kit-reference -->
| World model | Spearman | MMRV | Mean abs. coverage gap |
| --- | --- | --- | --- |
| Physics oracle (upper reference) | 0.80 | 0.023 | 0.025 |
| `world_model/wm.pt` (training seed 0) | 0.89 | 0.017 | 0.061 |
| same recipe, mean ± std over 3 training seeds | 0.78 ± 0.07 | 0.033 ± 0.012 | 0.051 ± 0.002 |
| Frozen world (lower reference) | undefined | 0.180 | 0.577 |
<!-- /card-table -->

The table is computed from the result files in the repository by `scripts/check_cards.py`. The frozen world gives every policy the same score, so its Spearman is undefined.

## Citation

Priyanshu Yadav. *Modo: An Open Simulator for Checking Whether Robot World Models Rank Policies Like Physics.* Technical report, 2026. DOI: 10.5281/zenodo.25065102
