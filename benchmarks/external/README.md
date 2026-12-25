# Outside world models

Two ways to score world models from other groups.

| Script | What it scores | Setting |
|---|---|---|
| `jepa_wms_modo.py` | DINO-WM and JEPA-WM Push-T models on **Modo's own tracks**, through `load_world_model` and Protocol 1.0 | Modo MuJoCo Push-T (transfer: the models were trained on pymunk Push-T) |
| `jepa_wms_pusht.py` | the same models in **their own setting** | pymunk Push-T from the same repository |

## One command on a Modo track: `jepa_wms_modo.py`

From the repository root:

```bash
git clone https://github.com/facebookresearch/jepa-wms
pip install einops timm tensordict omegaconf "ruamel.yaml" clusterscope
export MODO_JEPA_WMS_REPO=$PWD/jepa-wms

python -m modo_sim.cli --world-model benchmarks.external.jepa_wms_modo:DinoWM --track mixed --workers 1
python -m modo_sim.cli --world-model benchmarks.external.jepa_wms_modo:JepaWM --track mixed --workers 1
```

`python -m modo_sim.cli` is `modo-eval`; running it as a module from the repository root makes `benchmarks`
importable. Any track and option of `modo-eval` works (`--track quick` for a short check, `--seeds`, `--out`).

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

## Licences

Nothing from these projects is copied into Modo: their code and weights are downloaded from their own sources
when you run a script. Check the licences before you use results commercially.

| Model or component | Source | Licence |
|---|---|---|
| DINO-WM Push-T weights (`dino_wm_pusht`) and code as released in jepa-wms | [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) | CC BY-NC 4.0 (non-commercial) |
| JEPA-WM Push-T weights (`jepa_wm_pusht`) and code | [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms) | CC BY-NC 4.0 (non-commercial) |
| DINOv2 encoder (loaded by both models) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 |
| pymunk Push-T environment | bundled in jepa-wms | CC BY-NC 4.0, as part of jepa-wms |
