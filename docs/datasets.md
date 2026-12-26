# Datasets

Recorded datasets are published at [huggingface.co/datasets/clickpclick/modo-pusht](https://huggingface.co/datasets/clickpclick/modo-pusht).

`training/generate_dataset.py` records episodes in parallel, one compressed `.npz` file per episode (1,000 per `chunk_XXX` folder) (`rgb`, `state`, `action`, `reward`, `coverage`, `success`, `seed`) plus a `metadata.json`:

```bash
# World-model training data: 10,000 random-interaction episodes of 200 steps
python training/generate_dataset.py --policy random --episodes 10000 --workers 8 --out data/pusht_random

# Imitation-learning data: solved expert demonstrations
python training/generate_dataset.py --policy expert --episodes 1000 --workers 8 --out data/pusht_expert
```

| Policy | What it does | Pilot run (2 CPU cores) |
| --- | --- | --- |
| `random` | scripted pushes that move the block around the table while keeping it in view | 40 episodes in 1.4 min; block moving in 31% of steps; 1.4 MB per episode |
| `expert` | `PushTExpert` solving the task | 10 episodes in 1.1 min; 100% success |

At that rate, 10,000 random episodes take about 1.5 hours on an 8-core PC and about 14 GB of disk. Every episode is reproducible from its seed, and an interrupted run resumes where it stopped. Load one with `modo_sim.data.load_episode(path)`.

The generator also writes `manifest.json`, the SHA-256 of every episode file. `python -m modo_sim.data verify data/pusht_random` checks a copy or a download against it and lists missing, changed or unlisted files. Add `--write` to create a manifest for a folder that has none. Datasets without a manifest load as before.

## Minari (offline RL)

`scripts/export_minari.py` converts a folder of Modo episodes into a [Farama Minari](https://minari.farama.org) dataset, written locally:

```bash
pip install "minari[hdf5]"
python scripts/export_minari.py --data data/pusht_random --dataset-id modo/pusht-random-v0
python scripts/export_minari.py --data data/pusht_expert --dataset-id modo/pusht-expert-v0 --with-frames
```

Observations are the 11-D states (and the 128x128 frames with `--with-frames`), actions the delta actions, rewards the stored rewards; a solved episode ends with `terminations`, every other one with `truncations`. Load it with `minari.load_dataset("modo/pusht-random-v0")`. Nothing is uploaded.

## LeRobot EnvHub

Modo is on [LeRobot EnvHub](https://huggingface.co/docs/lerobot/envhub) as the Space [`clickpclick/modo-pusht-env`](https://huggingface.co/spaces/clickpclick/modo-pusht-env) (source: [`spaces/envhub_space/`](https://github.com/CLICKPCLICK/modo-website/tree/main/spaces/envhub_space) in modo-website), listed in LeRobot's [EnvHub environments](https://huggingface.co/collections/lerobot/envhub-environments-6ad0f5bf3fac8dbe626c17dc) collection. With LeRobot from GitHub main:

```bash
pip install -r https://huggingface.co/spaces/clickpclick/modo-pusht-env/resolve/main/requirements.txt
MUJOCO_GL=egl lerobot-eval --policy.path=<checkpoint> --env.type=envhub \
  --env.hub_path=clickpclick/modo-pusht-env@<commit> --env.trust_remote_code=true
```

Other tasks: pass `"task"` in `--env.make_env_kwargs` (or `make_env(task, ...)` in Python). The options are `ModoPushT-v0` (the default), `ModoPushL-v0`, `ModoPushTPosts-v0`, `ModoPushU-v0`, `ModoPushTContact-v0`, `ModoPushTGoal-v0` and `ModoPickPlace-v1`. The push tasks use Push-T's keys. On `ModoPushTGoal-v0`, `environment_state` also ends with the episode's target pose (x, y, yaw). On `ModoPickPlace-v1`, `agent_pos` is the hand position and finger opening, `environment_state` is the 13-number task state, and the action is the 4-D delta (`action_mode="delta"`).

## LeRobot format

`scripts/export_lerobot.py` converts the episodes into a [LeRobot](https://github.com/huggingface/lerobot) v3 dataset (128x128 video, pusher position, full 11-D state, position and delta actions, reward, coverage, success), so LeRobot's own policies can train on Modo data directly:

```bash
pip install "lerobot[dataset]"
python scripts/export_lerobot.py --src data/pusht_expert --repo-id <user>/modo-pusht-expert-lerobot [--push]
```
