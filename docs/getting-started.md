# Get started

## Install

```bash
pip install modo-sim               # from PyPI; add "modo-sim[train]" for the training examples
```

From source (for development):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"            # add ",train" for the PPO example
pytest
```

## Optional extras

`pip install modo-sim` installs the simulator, the environments and the result tools (`modo-eval list`,
`modo-eval verify`, `modo-eval doctor`) with four dependencies: Gymnasium, MuJoCo, NumPy and
Pillow. Everything else comes with an extra, `pip install "modo-sim[EXTRA]"`, several at once as
`"modo-sim[train,bench]"`:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `train` | PyTorch, Stable-Baselines3, huggingface_hub | `modo-eval` benchmark runs, training scripts, the Fidelity Kit and `hf://` models |
| `bench` | MuJoCo 4.2.0 (pinned) | canonical benchmark numbers (the ground truth is defined for this build; Python 3.11+) |
| `onnx` | onnx, onnxruntime | `scripts/export_onnx.py`, the browser demo export |
| `mjx` | MuJoCo MJX 4.2.0 (pinned) | the [EXPERIMENTAL] batched MJX backend |
| `trifinger` | zarr (below 3), lmdb | reading the TriFinger RL Datasets (`modo_sim.real.trifinger`) |
| `camera` | OpenCV (headless) | the camera model for pixel world models (`modo_sim.real.camera`, `benchmarks/camera_model.py`) |
| `dev` | pytest, nbformat, pandas, pyarrow, SciPy, onnx, onnxruntime, OpenCV (headless) | the test suite |

`scripts/check_extras.py` checks that the core modules import none of these packages and that each extra
installs cleanly; CI runs it for the core install and for every extra (`.github/workflows/extras.yml`).

## Check the installation

```bash
modo-eval doctor                   # add --json for machine-readable output, --no-render to skip the rendering check
```

It checks the Python and MuJoCo versions (and whether MuJoCo is the benchmark's pinned build), a physics step in
`ModoPushT-v0`, rendering (in a separate process, with the current `MUJOCO_GL`), the optional extras, whether the
cache folders (`MODO_CACHE`, the Hugging Face cache, `.modo_gt_cache`) are writable, and internet-free mode
(`HF_HUB_OFFLINE=1` with the Fidelity Kit in the local cache). Every row is `OK`, `WARN` or `FAIL`, with a fix
under each problem. It uses no network and exits 1 if any check fails.

## Offline runs

Clusters often have no internet on the compute nodes. modo-sim downloads only from the Hugging Face Hub: the
Fidelity Kit (Diffusion Policy checkpoints and World Model v0) for `modo-eval`, `hf://` world models, and the
files `modo-eval reproduce` needs. Fetch them once on a machine with internet, then run offline:

```bash
modo-eval prefetch --track quick mixed                        # the kit files of these tracks
modo-eval prefetch --track mixed --world-model kit hf://owner/repo/wm.pt@<commit>   # plus world models
MODO_OFFLINE=1 modo-eval --world-model my_wm:MyWorldModel --track mixed            # no download is attempted
```

- `MODO_OFFLINE=1` (or Hugging Face's own `HF_HUB_OFFLINE=1`) forbids every download. Files come from the local
  cache (`HF_HOME`, by default `~/.cache/huggingface`) or from `--kit-dir`. A missing file stops the run before
  any rollout with a message that names the repository and the files and says how to fetch them.
- To prepare the cache on another machine, run `modo-eval prefetch` there with the same `HF_HOME` (or
  `--kit-dir DIR`) and copy that folder to the cluster.
- `modo-eval doctor` reports whether offline mode is on and whether the kit is in the cache.

CI checks this: it warms the cache, cuts the network and runs the quick track with `MODO_OFFLINE=1`
(`.github/workflows/offline.yml`).

## Use

```python
import gymnasium as gym
import modo_sim  # registers "ModoPushT-v0"

env = gym.make("ModoPushT-v0", obs_mode="state")      # or "rgb_state" for 128x128 images
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["coverage"], info["iou"], info["is_success"])
env.close()
```

`reset_mode="wide"` (opt-in) draws harder, out-of-distribution start states: the block at least 10 cm from the target and turned more than 90 degrees, and the pusher at least 18 cm away. `modo_sim.bench.splits.ood_env_kwargs()` gives the matching seed range (from 600000). The default start states are unchanged.

`mass_range=(lo, hi)` and `friction_range=(lo, hi)` (opt-in) scale the block's mass and its friction with the table by a factor drawn per episode from the reset seed; `info["domain"]` reports the factors. Without them the physics is unchanged.

Run the demo (FPS benchmark, GIF of a solved episode, expert success rate):

```bash
python examples/demo_rollout.py --eval 20
```

Collect random-action transitions from 8 environments at once (`modo_sim.make_vec`) into one `.npz` file:

```bash
python examples/vector_collect.py --num-envs 8 --steps 500 --out data/random_vec.npz
```

Train PPO with an off-the-shelf library:

```bash
pip install -e ".[train]"
python training/train_ppo.py --timesteps 100000
```

## Vectorized environments

Run many copies at once for faster training and data collection:

```python
import modo_sim

if __name__ == "__main__":  # needed for "async" on Windows and macOS
    envs = modo_sim.make_vec(num_envs=8, vectorization_mode="async", obs_mode="rgb_state")
    obs, info = envs.reset(seed=0)            # obs["rgb"] has shape (8, 128, 128, 3)
    obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
    envs.close()
```

`"async"` puts each copy in its own process and pays off for image observations; for cheap state-only runs, `"sync"` is often as fast.

`make_vec` works for every registered task (`env_id=`), with `state` or `rgb_state` observations. Copy `i` is reset with `seed + i`, so a seeded reset gives the same batch every time:

```python
envs = modo_sim.make_vec(num_envs=4, vectorization_mode="sync", env_id="ModoPickPlace-v1", obs_mode="state")
obs, info = envs.reset(seed=0)            # copies use seeds 0, 1, 2, 3
envs.close()
```

## Headless rendering (`MUJOCO_GL`)

- **Windows:** see [Windows](windows.md) for install steps and common problems. In a normal desktop session MuJoCo uses the native OpenGL context automatically. For headless or CI runs, set `MUJOCO_GL=osmesa` (with OSMesa available) or use `obs_mode="state"`.
- **Linux headless / SSH / Docker:** `export MUJOCO_GL=egl` (GPU) or `export MUJOCO_GL=osmesa` (CPU) before starting Python.

## Long command lines

Keep the options of a run in a YAML or JSON file and pass it with `modo-eval --config run.yaml`; see [Config files](config.md).
