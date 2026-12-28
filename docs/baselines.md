# Baselines

Behaviour cloning (`training/train_bc.py`): a 3-layer MLP (512 units) learns state to action from the 1,000 expert demonstrations on Hugging Face (`pusht_expert`, 958 successful episodes, 90/10 train/validation split), then is tested on 50 seeds that are not in the dataset (100000 to 100049).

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
python training/train_bc.py --data data/pusht_expert --epochs 120
```

## Diffusion Policy

`training/train_diffusion.py` is a compact, dependency-free re-implementation of the CNN Diffusion Policy (Chi et al., 2023) with the paper's Push-T settings: observation horizon 2, 16 predicted actions, 8 executed, 100 DDPM steps for training and 16 DDIM steps at test time, EMA weights. It uses **position actions** (`ModoPushT-v0(action_mode="position")`), which the paper found far better than velocity control; the expert's delta actions are converted exactly with `MujocoBackend.delta_to_position`, and the network predicts targets relative to the current pusher position.

| Policy (unseen seeds) | Success (coverage at least 0.95) | Final coverage | Max coverage |
| --- | --- | --- | --- |
| Expert (scripted planner), 50 seeds | 98% | | |
| **Diffusion Policy**, U-Net 128/256/512, 100k steps, Kaggle T4 (4.3 h), 100 seeds | **92%** | **0.95** | **0.96** |
| Diffusion Policy, 4.5M params, 30k steps, 2-core CPU (2.5 h), 50 seeds | 48% | 0.93 | 0.95 |
| Behaviour cloning MLP, 250 epochs | 34% | 0.81 | |

The GPU model is the paper-size network (U-Net widths 128/256/512, batch 256) trained for 100k steps with `research/notebooks/kaggle_full_pipeline.ipynb` on one free Kaggle T4; it nearly closes the gap to the privileged scripted expert. The CPU model (widths 64/128/256, batch 128, 30k steps) shows what a laptop-class machine reaches. The paper reports 0.95 maximum coverage for state-based Diffusion Policy on its own 2-D Push-T with 200 human demos; the tasks differ, so treat that as a sanity check, not a benchmark comparison.

```bash
python training/train_diffusion.py --data data/pusht_expert --steps 100000 --ckpt-every 10000
python training/train_diffusion.py --eval-ckpts dp_pusht_state_step*.pt --eval-episodes 100
```

### Insertion on CPU [EXPERIMENTAL]

`--preset insert-cpu` is a small configuration for `ModoInsert-v0`: U-Net widths 32/64/128, batch 64, 30,000 steps, 8 DDIM steps at test time, 20 evaluation episodes. It is meant to train on a CPU in hours. It saves an EMA checkpoint and the training state every 1,000 steps, and uses `--batch-order seeded`: each epoch's order comes from the seed and the epoch number, so a run resumed with `--resume` ends with exactly the weights of an uninterrupted run. `--stop-after N` ends a session after N steps in total and keeps the training state. Options given on the command line override the preset. The data are the insertion expert's episodes in the usual dataset format:

```bash
python training/generate_dataset.py --env-id ModoInsert-v0 --policy expert --episodes 500 --out data/insert_expert
python training/train_diffusion.py --preset insert-cpu --data data/insert_expert \
    --resume runs/dp_insert/train_state.pt --save runs/dp_insert/dp_insert.pt
```

No insertion policy is trained or published yet. The default batch order (`loader`, PyTorch's data loader) is unchanged for the other tasks.
