# World Model v0

`modo_sim/neural/world_model.py` is a small action-conditioned latent world model: a 64x64 convolutional autoencoder (16x8x8 latents), a **state probe** that reads the pusher and T-block pose out of a latent, and a FiLM-conditioned latent dynamics network trained with noise on the context latents (as in the 2026 Interactive World Simulator paper) and 4-step unrolling. Because MuJoCo knows the exact state behind every frame, Modo scores imagined rollouts in physical units, not only pixels. `training/train_world_model.py` trains and evaluates it.

Open-loop prediction on held-out episodes. The GPU model was trained on a free Kaggle T4 (2,000 `pusht_random` episodes, autoencoder width 64, 2.4M + 1.4M parameters, about 90 minutes, 50 held-out episodes); the CPU model on a 2-core CPU (300 episodes, width 32, 0.6M + 1.4M parameters, about 1.7 hours, 20 held-out episodes, 128 windows):

| Steps ahead (50 steps = 1 s) | 1 | 5 | 10 | 25 | 50 |
| --- | --- | --- | --- | --- | --- |
| T-block position error, cm, **GPU model** | **0.13** | **0.24** | **0.38** | **0.82** | **1.88** |
| T-block position error, cm, CPU model | 0.35 | 0.52 | 0.78 | 1.51 | 2.65 |
| "nothing moves" baseline, cm (CPU held-out set) | 0.17 | 0.76 | 1.51 | 3.52 | 6.15 |
| T-block yaw error, degrees, **GPU** / CPU | **0.4** / 1.2 | **0.8** / 2.1 | **1.6** / 3.7 | **4.1** / 8.6 | **8.5** / 17.1 |
| Pusher position error, cm, **GPU** / CPU | **0.18** / 0.68 | **0.27** / 0.71 | **0.44** / 1.01 | **0.93** / 1.68 | **1.85** / 2.92 |
| PSNR, dB, **GPU** / CPU | **41.9** / 32.2 | **37.5** / 30.2 | **34.5** / 28.6 | **30.5** / 25.8 | **26.9** / 24.2 |

More data and a wider autoencoder roughly halve every error; the GPU model also beats the "nothing moves" baseline at a single step, which the CPU model did not. Its probe reads the T-block from a real frame's latent with 0.16 cm error, and its action-shuffle ratio (below) is 10.2. CPU-model notes: it beats the "nothing moves" baseline from 5 steps on; at 1 step it is worse because the probe itself has about 0.5 cm error. The **action-shuffle test** (Hansen and Wang, 2026; error with another episode's actions divided by error with the true actions, first 10 steps) is 4.5, so the model clearly uses the actions. The CPU model's imagined frames blur after about 25 steps; the GPU model's do not (see the diffusion decoder result below). `research/results/push_t/world_model_v0_rollouts.gif` shows ground truth (top) against imagination (bottom).

## Phase 2 gate: a policy trained inside the world model, tested in MuJoCo (Kaggle run 36)

The scripted expert collects 500 Push-T demonstrations (seeds 0 to 499) **inside a learned world model**: the first frames come from MuJoCo, then every state comes from the world model (`examples/imagined_demos.py`). A state Diffusion Policy is trained on the episodes the world model counts as solved and then run in **real MuJoCo** on 100 unseen seeds. The baseline is the same recipe trained on real expert demonstrations from the same 500 seeds.

| Policy trained on | Training episodes | Success in MuJoCo (100 unseen seeds) | Mean final coverage |
| --- | --- | --- | --- |
| Real expert demos (baseline) | 478 | **86%** | 0.96 |
| Imagined demos, large world model (256-wide dynamics, 20% expert data) | 497 | **81%** | 0.94 |
| Imagined demos, kit world model (random data) | 295 | 61% | 0.92 |

**The gate is passed with the larger world model:** a policy that never saw a MuJoCo state during training succeeds on 81% of unseen seeds, 5 points below the policy trained on real demos. With one training run per policy and 100 evaluation episodes (standard error about 4 points), the two are close; the random-data kit model gives a clearly weaker policy, partly because the expert solves only 59% of its episodes inside it, so it yields fewer demos.

Two caveats. First, the actions in the imagined demos come from the scripted expert, which plans on its own MuJoCo copy synced to each imagined state; the policy never sees physics, but its teacher does, so this tests whether imagined *states* are good enough to learn from, not whether a policy can be found without physics. Second, imagined trajectories drift: replaying the imagined action sequences open-loop in MuJoCo succeeds in only 0.2% (kit) and 3.6% (large model) of episodes, even though the closed-loop policies trained on them work. File: `research/results/push_t/phase2_policy_in_world_model.json`.

## A pixel-space world model

`modo_sim/neural/pixel_world_model.py` is a world model of a different kind: it imagines the next 128x128 frame (a
small convolutional U-Net, the action entering every resolution, predicting the change from the last frame), and the
benchmark reads poses from its frames with the standard pose reader, exactly as for any image model (the `frames:`
form). Trained on the same data as World Model v0, it shows whether frame prediction ranks policies better or worse
than a latent model with a probe. Before training it predicts "nothing moves", so an untrained model is a frozen world.

```bash
python training/train_pixel_world_model.py --data data/pusht_random --out runs/pixel_wm --steps 30000   # GPU; resumable
MODO_PIXEL_WM_CKPT=runs/pixel_wm/pixel_wm.pt \
    modo-eval --world-model frames:modo_sim.neural.pixel_world_model:PixelWorldModel --track mixed
```

Compare it with the `oracle-readout` reference (the physics oracle seen through the same pose reader), which is the
best any frame-predicting model can score. The Kaggle notebook is
`research/notebooks/runs/kaggle_pixel_world_model_gpu.ipynb`.
