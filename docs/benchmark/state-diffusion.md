# State diffusion world model [EXPERIMENTAL]

The world models in the repo either predict the next state deterministically (the MLP world model, the PETS-style ensemble, the ridge and k-NN models) or carry a latent state (RSSM, the JEPA adapters). Diffusion dynamics models behave differently: they learn a distribution over the next state and sample from it. `modo_sim/neural/state_diffusion.py` is a small one on the 11-D Push-T state that trains on a CPU, so the benchmark covers a third family.

## The model

- **What it predicts**: the change of the state over one 20 ms step, given the state and the delta action. Inputs and outputs are in the block's frame, as in the [block-frame ridge and k-NN models](simple-dynamics.md), and standardised on the training data.
- **Denoiser**: an MLP (`--hidden`, `--layers`) that predicts the noise added to the target, given the noisy target, the inputs and the noise level. It is trained with a cosine noise schedule of `--train-steps` levels (Nichol and Dhariwal, 2021).
- **Sampling**: deterministic DDIM updates (Song, Meng and Ermon, 2021) over `--sample-steps` noise levels per imagined step. At every update the predicted clean target is clipped to five training standard deviations, as is usual for diffusion sampling.
- **Determinism**: every episode's starting noise comes from its own generator, seeded with `--sample-seed` at each reset. The same context and actions always give the same rollout, and a batch gives the same rollouts as one episode at a time.

Two adapters: `StateDiffusionWM` for the image tracks reads the start state from the context frames with the standard pose reader. `StateDiffusionStateWM` for the state tracks starts from the true context state.

## Running it

```bash
python training/generate_dataset.py --policy random --episodes 1000 --out data/pusht_random
python training/train_state_diffusion.py --data data/pusht_random --out runs/state_diffusion --steps 20000
MODO_STATE_DIFFUSION_CKPT=runs/state_diffusion/last.pt \
    modo-eval --track quick --world-model modo_sim.neural.state_diffusion:StateDiffusionWM
MODO_STATE_DIFFUSION_CKPT=runs/state_diffusion/last.pt \
    modo-eval --track quick-state --world-model modo_sim.neural.state_diffusion:StateDiffusionStateWM
```

Training saves `runs/state_diffusion/last.pt` every `--save-every` steps (default 1000); running the same command again resumes from it, and a resumed run ends with the same weights as an uninterrupted one.

## Limits

- One sample per step: a rollout is one draw from the model, not an average. Rank agreement over several sampling seeds needs several runs with different `--sample-seed`.
- A one-step model rolled out over a whole episode compounds its errors; nothing here is trained for multi-step accuracy.
- State only: it says nothing about diffusion models of images.
