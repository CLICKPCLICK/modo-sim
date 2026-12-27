# Outside world models

Ways to score world models from other groups.

| Script | What it scores | Setting |
|---|---|---|
| `jepa_wms_modo.py` | DINO-WM and JEPA-WM Push-T models on **Modo's own tracks**, through `load_world_model` and Protocol 1.0 | Modo MuJoCo Push-T (transfer: the models were trained on pymunk Push-T) |
| `dinowm_modo.py` | a DINO-WM-style model (frozen DINOv2, learned predictor, pose read-out) **trained on Modo's Push-T data**, through `load_world_model` and Protocol 1.0 | Modo MuJoCo Push-T (in-domain) |
| `jepa_wms_pusht.py` | the same models in **their own setting** | pymunk Push-T from the same repository |
| `lewm_modo.py` | LeWorldModel **trained on Modo's Push-T data**, through `load_world_model` and Protocol 1.0 | Modo MuJoCo Push-T (in-domain) |
| `dreamerv3_modo.py` | a DreamerV3-style world model (discrete-latent RSSM, KL balancing, symlog) **trained on Modo's Push-T images**, through `load_world_model` and Protocol 1.0 | Modo MuJoCo Push-T (in-domain) |
| `tdmpc2_modo.py` | a TD-MPC2-style latent world model (TD-MPC2's encoder and dynamics) **trained on Modo's Push-T data** | Modo MuJoCo Push-T (in-domain) |
| `diamond_modo.py` | a DIAMOND-style **diffusion** world model (EDM denoiser conditioned on past frames and actions, few-step sampling) **trained on Modo's Push-T frames**; its frames are read with the standard pose reader (`frames:` spec) | Modo MuJoCo Push-T (in-domain) |
| `vjepa2ac_modo.py` | V-JEPA 2-AC (frozen V-JEPA 2 ViT-g encoder, action-conditioned predictor) with its predictor **fine-tuned on Modo's Push-T data** and a pose read-out, through `load_world_model` and Protocol 1.0 | Modo MuJoCo Push-T (released weights, fine-tuned in-domain) |

## One command on a Modo track: `jepa_wms_modo.py`

From the repository root:

```bash
git clone https://github.com/facebookresearch/jepa-wms
pip install einops timm tensordict omegaconf "ruamel.yaml" clusterscope
export MODO_JEPA_WMS_REPO=$PWD/jepa-wms

modo-eval --world-model benchmarks.external.jepa_wms_modo:DinoWM --track mixed --workers 1
modo-eval --world-model benchmarks.external.jepa_wms_modo:JepaWM --track mixed --workers 1
```

Run it from the repository root: `modo-eval` imports `package.module:Class` world models from the working
folder. Any track and option of `modo-eval` works (`--track quick` for a short check, `--seeds`, `--out`).

What happens on the first run of each model:

1. **Checkpoint download.** The repository's `hubconf.py` downloads the weights (`dino_wm_pusht` or
   `jepa_wm_pusht`) from Hugging Face `facebook/jepa-wms`, or from `dl.fbaipublicfiles.com` if that fails. The
   models load DINOv2 through `torch.hub`.
2. **Read-out.** The release has no state read-out, and none for Modo images, so a small conv net on the model's
   16 x 16 DINOv2 patch grid is trained to predict Modo's 6-D pose from encoded Modo frames (random play from
   training start states, never the benchmark's). It is cached as
   `~/.cache/modo-sim/external/<model>_modo_readout.pt` (or under `$MODO_CACHE`).

How the adapter connects the two tasks (details in the module docstring):

| | Modo | pymunk Push-T (the models' training data) | Adapter |
|---|---|---|---|
| Image | 128 x 128, overhead | 224 x 224, overhead | bilinear resize to 224 |
| Workspace | +-0.315 m, y up | 512 px window, y down | `px = (x + 0.315) / 0.63 * 512`, `py = (0.315 - y) / 0.63 * 512` |
| Action | delta, 1.0 = 2 cm, every 20 ms | relative target, 1.0 = 100 px, every 0.1 s; 5 per model step | 25 Modo actions -> one model step of 5 equal pymunk actions with the same displacement |
| Pose output | pusher, block, yaw | latent | trained read-out to Modo's pose; between model steps the pusher is dead-reckoned and the block keeps the last prediction |
| Proprio | none | agent position and velocity | read-out pusher position of the context frame, zero velocity |

Differences the adapter cannot remove, so a score here measures how well the models **transfer**, not their
quality on the task they were trained on: Modo's T has different proportions, colours, lighting and goal marker;
MuJoCo friction and a position-following pusher differ from pymunk's PD-driven agent; and a policy decides inside
each 0.5 s chunk on dead-reckoned block poses.

Tests: `tests/test_external_adapters.py` runs the adapter end to end with a stand-in model (no download, no GPU):
coordinates, chunking, resizing, the interface, `load_world_model`, batching and the read-out training.

## LeWorldModel trained on Modo data: `lewm_modo.py`

LeWorldModel (Maes, Le Lidec, Scieur, LeCun and Balestriero, arXiv:2603.19312) is a small JEPA world model: a
ViT-tiny encoder, a transformer predictor conditioned on action chunks, and a next-embedding loss plus the SIGReg
regulariser. `lewm_modo.py` builds it from the le-wm repository's own classes, trains it with the same loss on
Modo's public Push-T data (`clickpclick/modo-pusht`), trains a read-out from its embedding to Modo's pose, and
saves both in one bundle. Because it learns from Modo's own frames and actions, no conversion to another
simulator is needed.

```bash
git clone https://github.com/lucas-maes/le-wm
pip install transformers einops
python benchmarks/external/lewm_modo.py train --repo le-wm --data data/pusht_random --out lewm_modo.pt
export MODO_LEWM_REPO=$PWD/le-wm MODO_LEWM_BUNDLE=$PWD/lewm_modo.pt
python -m modo_sim.bench.check --world-model benchmarks.external.lewm_modo:LeWM
modo-eval --world-model benchmarks.external.lewm_modo:LeWM --track mixed --workers 1
```

Training needs a GPU: `benchmarks/external/lewm_modo_kaggle.ipynb` downloads the data, trains, checks and scores
on a free T4. Inside the benchmark, Modo's 20 ms actions are passed to the model in chunks of `frameskip` (5, as
in le-wm's Push-T setup); between model steps the pusher is dead-reckoned and the block keeps the last read-out.
`tests/test_lewm_adapter.py` checks the training windows, preprocessing, chunking, loading and batch/non-batch
agreement with a stand-in model.

## DINO-WM trained on Modo data: `dinowm_modo.py`

The in-domain counterpart of the DINO-WM transfer scores above: the DINO-WM recipe (frozen DINOv2 ViT-S/14
encoder, a transformer predictor over pooled patch tokens, conditioned on the actions) written from the paper's
description and trained on Modo's random-play frames, with a pose read-out trained jointly. No jepa-wms code is used.

```bash
python benchmarks/external/dinowm_modo.py train --data data/pusht_random --out runs/dinowm_modo   # GPU
export MODO_DINOWM_CKPT=runs/dinowm_modo/dinowm_modo.pt
modo-eval --world-model benchmarks.external.dinowm_modo:DinoWMModo --track mixed --workers 1
```

Training caches the encoded frames and resumes from `<out>/train_state.pt` after an interruption. The Kaggle
notebook is `research/notebooks/runs/kaggle_dinowm_in_domain_gpu.ipynb`; tests with a stand-in backend are in
`tests/test_dinowm_modo.py`.

## In their own setting: `jepa_wms_pusht.py`

The release has no Push-T state read-out, so `readout` trains a small one on the model's DINOv2 patch features
of pymunk frames. `track` runs seven state-based policies (a sampling planner at four noise levels, a policy that
drives at the block, random, hold) in the real pymunk env and inside the world model, and compares the two
rankings with Spearman and MMRV. A read-out oracle (real env, but the policy sees the read-out of the real frame)
separates the read-out's error from the world model's.

```bash
pip install "pymunk<7" shapely gym pygame einops timm tensordict omegaconf "ruamel.yaml" clusterscope
python benchmarks/external/jepa_wms_pusht.py readout --repo jepa-wms --model dino_wm_pusht --out ro.pt
python benchmarks/external/jepa_wms_pusht.py track   --repo jepa-wms --model dino_wm_pusht --readout ro.pt
```

Use `--model jepa_wm_pusht` for JEPA-WM. The script's docstring lists the other options.

## A diffusion world model on Modo frames: `diamond_modo.py`

DIAMOND (Alonso et al., NeurIPS 2024, arXiv:2405.12399) generates the next frame with a diffusion model
conditioned on the last frames and actions. `diamond_modo.py` is a clean implementation from the paper (no code
from the MIT-licensed reference repository, no pretrained weights): an EDM-preconditioned U-Net denoiser whose
input is the noisy next frame stacked with the past frames, with actions and the noise level entering through
adaptive group norm, trained with the EDM loss and sampled with a few Euler steps.

Because it predicts images, not poses, it is scored through the `frames:` spec: every imagined frame is read with
the standard pose reader, like any other image model (the `oracle-readout` reference shows the reader's own
error).

| Setting | Value |
|---|---|
| Denoiser frame size | 64 x 64 (the paper's Atari size; `--img 128` for the native size); frames are resized to 128 x 128 for the pose reader |
| Past frames seen | 4 (the benchmark gives 2 on reset; the first is repeated) |
| Denoising steps per frame | 3 Euler steps (`MODO_DIAMOND_STEPS` changes it at scoring time) |
| Sampling noise | seeded by the context frames, so a rollout is deterministic |

```bash
python benchmarks/external/diamond_modo.py --data data/pusht_random --out runs/diamond --steps 40000
MODO_DIAMOND_CKPT=runs/diamond/last.pt python -m modo_sim.bench.check \
    --world-model frames:benchmarks.external.diamond_modo:DiamondPredictor
MODO_DIAMOND_CKPT=runs/diamond/last.pt modo-eval \
    --world-model frames:benchmarks.external.diamond_modo:DiamondPredictor --track mixed
```

Training is resumable (`runs/diamond/last.pt`) and needs a GPU:
`research/notebooks/runs/kaggle_diamond_gpu.ipynb` trains, checks and scores on a free T4.
`tests/test_diamond_modo.py` checks the EDM coefficients and schedule, the sampler (with a stand-in denoiser that
returns the last frame), deterministic rollouts, resume, checkpoint loading and the API check.

## V-JEPA 2-AC fine-tuned on Modo data: `vjepa2ac_modo.py`

V-JEPA 2-AC (Assran et al., arXiv:2506.09985) pairs a frozen V-JEPA 2 ViT-g video encoder with a frame-causal
predictor conditioned on actions and robot states, post-trained on DROID. The adapter builds both from your clone
of `facebookresearch/vjepa2`, downloads the released checkpoint at run time, swaps the predictor's 7-D action and
state layers (DROID end effector) for 2-D Modo layers (mean action of one model step; pusher position), encodes
Modo frames once and fine-tunes the predictor on the cached tokens with the paper's teacher-forcing and rollout L1
losses, while a small read-out learns Modo's pose from a token grid.

```bash
git clone https://github.com/facebookresearch/vjepa2 && pip install timm einops
export MODO_VJEPA2_REPO=$PWD/vjepa2
python benchmarks/external/vjepa2ac_modo.py encode --data data/pusht_random --cache /tmp/vjepa2_tokens
python benchmarks/external/vjepa2ac_modo.py train --cache /tmp/vjepa2_tokens --out runs/vjepa2ac
export MODO_VJEPA2AC_BUNDLE=runs/vjepa2ac/last.pt
python -m modo_sim.bench.check --world-model benchmarks.external.vjepa2ac_modo:VJepa2AC
modo-eval --world-model benchmarks.external.vjepa2ac_modo:VJepa2AC --track mixed --workers 1
```

| Setting | Value |
|---|---|
| Frames | 128 x 128 resized to 256 x 256, each repeated to fill one 2-frame tubelet; 16 x 16 tokens of 1408 numbers |
| Model step | 5 Modo steps (0.1 s); the pusher is dead-reckoned in between and the block keeps its last read-out |
| History | 4 model steps |
| Token cache | float16, about 0.7 MB per kept frame (100 episodes by default) |

Both steps are resumable (the cache skips encoded episodes; training resumes from `last.pt`) and need a GPU:
`research/notebooks/runs/kaggle_vjepa2ac_gpu.ipynb` runs them on a free T4. `tests/test_vjepa2ac_modo.py` checks
the tubelets, chunking, the resumable cache, the losses, resume, the adapter's chunking and dead reckoning and the
API check with a stand-in encoder and predictor (no download).

## Licences

Nothing from these projects is copied into Modo: their code and weights are downloaded from their own sources
when you run a script. Check the licences before you use results commercially.

| Model or component | Source | Licence |
|---|---|---|
| DINO-WM Push-T weights (`dino_wm_pusht`) and code as released in jepa-wms | [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) | CC BY-NC 4.0 (non-commercial) |
| JEPA-WM Push-T weights (`jepa_wm_pusht`) and code | [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) | CC BY-NC 4.0 (non-commercial) |
| DINOv2 encoder (loaded by both models) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 |
| pymunk Push-T environment | bundled in jepa-wms | CC BY-NC 4.0, as part of jepa-wms |
| LeWorldModel code (`jepa.py`, `module.py`) | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) | MIT |
| ViT encoder implementation | [huggingface/transformers](https://github.com/huggingface/transformers) | Apache-2.0 |
| Training data for `lewm_modo.py` | [clickpclick/modo-pusht](https://huggingface.co/datasets/clickpclick/modo-pusht) (Modo's own) | see the dataset card |
| `dinowm_modo.py`: model code (written for Modo from the DINO-WM paper, no jepa-wms code) | this repository | Apache-2.0 |
| `dinowm_modo.py`: DINOv2 ViT-S/14 encoder, downloaded at run time and kept frozen | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 |
| Training data for `dinowm_modo.py` | [clickpclick/modo-pusht](https://huggingface.co/datasets/clickpclick/modo-pusht) (Modo's own) | see the dataset card |
| `tdmpc2_modo.py`: TD-MPC2's encoder and dynamics layers, from a checkout made at run time (no code copied) | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) | MIT |
| `diamond_modo.py`: model code (written for Modo from the DIAMOND paper; the reference implementation [eloialonso/diamond](https://github.com/eloialonso/diamond) is MIT, nothing copied) | this repository | Apache-2.0 |
| Training data for `diamond_modo.py` | [clickpclick/modo-pusht](https://huggingface.co/datasets/clickpclick/modo-pusht) (Modo's own) | see the dataset card |
| V-JEPA 2-AC code (encoder and predictor classes, loaded from your clone) | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) | MIT for most of the repository (README; three augmentation files are Apache-2.0) |
| V-JEPA 2-AC checkpoint `vjepa2-ac-vitg.pt`, downloaded at run time | `dl.fbaipublicfiles.com/vjepa2` | no separate statement; released through the repository above. The V-JEPA 2 encoder model cards on Hugging Face (`facebook/vjepa2-vitg-fpc64-256`) state Apache-2.0 |
| `vjepa2ac_modo.py`: adapter, Modo action and state layers, read-out | this repository | Apache-2.0 |

## TD-MPC2-style latent world model: `tdmpc2_modo.py`

TD-MPC2 (Hansen, Su, Wang, ICLR 2024; https://github.com/nicklashansen/tdmpc2, **MIT licence**) is used from a
checkout made at run time, pinned to commit `332f19e4aba4bffe2dc736f45ea7f7bdc585903a`; no TD-MPC2 code is copied
into Modo. The script builds TD-MPC2's 64 x 64 conv encoder and SimNorm MLP dynamics with its own `common.layers`
functions, trains them on Modo episodes with TD-MPC2's latent consistency loss plus a pose read-out (in place of the
reward and value heads), and scores the result through `load_world_model`:

```bash
git clone https://github.com/nicklashansen/tdmpc2 && git -C tdmpc2 checkout 332f19e4aba4bffe2dc736f45ea7f7bdc585903a
pip install tensordict
python benchmarks/external/tdmpc2_modo.py train --repo tdmpc2 --data data/pusht_random --out runs/tdmpc2
export MODO_TDMPC2_REPO=$PWD/tdmpc2 MODO_TDMPC2_CKPT=$PWD/runs/tdmpc2/last.pt
python -m modo_sim.bench.check --world-model benchmarks.external.tdmpc2_modo:TDMPC2Modo
modo-eval --world-model benchmarks.external.tdmpc2_modo:TDMPC2Modo --track mixed --workers 1
```

Training saves `last.pt` every 1,000 steps and resumes from it. `tdmpc2_modo_kaggle.ipynb` runs all of it on a
free T4.
