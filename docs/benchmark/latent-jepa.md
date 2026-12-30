# [EXPERIMENTAL] A small latent JEPA-style world model on a CPU

`modo_sim.neural.latent_jepa` is an in-repo latent world model that trains on a laptop CPU, so latent world models
can be studied in Modo without a GPU or a large pretrained encoder.

## How it works

- **Encoder:** a small CNN turns a 64x64 frame (the 128x128 render averaged 2x2) into a latent vector.
- **Target encoder:** an exponential moving average of the encoder, not trained by gradients. Its embeddings of the
  true future frames are the targets.
- **Predictor:** an MLP that updates the latent from the delta action. Training rolls it out for several steps from
  one encoded frame and compares each predicted latent with the target embedding (mean squared error).
- **Collapse guard:** a variance term keeps each latent dimension's spread within a batch above 1.
- **Probe:** a linear read-out from latents to the 6-D pose that the benchmark scores. It is trained on the encoder's
  latents with stop-gradient, so the latent space itself gets no pose labels. Rollouts are decoded with it.

## Train and score

```bash
python training/generate_dataset.py --policy random --episodes 1000 --out data/pusht_random
python training/train_latent_jepa.py --data data/pusht_random --out runs/latent_jepa --steps 20000
MODO_LATENT_JEPA_CKPT=runs/latent_jepa/latent_jepa.pt \
    modo-eval --world-model modo_sim.neural.latent_jepa:LatentJEPAWorldModel --track quick
```

Training saves `runs/latent_jepa/train_state.pt` every `--save-every` steps, and the same command resumes from it
(`--max-minutes` stops cleanly before a session limit).

## Limits versus published models

Published latent world models for manipulation, such as DINO-WM and V-JEPA 2-AC, use large pretrained vision
encoders, higher resolution and GPU training. This model has none of that: a few hundred thousand parameters, 64x64
input, an encoder trained from scratch on one simulator, and a linear probe fitted on that simulator's true poses.
Its scores say how this small model does; they are not a reproduction of those models. No trained checkpoint or
result is committed yet; the full training run is done separately.
