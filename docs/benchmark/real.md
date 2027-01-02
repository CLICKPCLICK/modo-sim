# Real episodes: the record format

Real robot data enters Modo from several places: the real Push-T dataset of Diffusion Policy (`scripts/real2sim/`, `benchmarks/real_pusht_track.py`), policy-ranking studies with real ground truth (`modo_sim.bench.real_results`) and home recordings. `modo_sim.real.records` gives all of them one record type, `RealEpisode`, so that every analysis reads real data the same way whatever its source.

```python
from modo_sim.real import from_track, read_episodes, write_episodes

episodes = from_track("real_pusht_track.npz")       # one RealEpisode per dataset episode
write_episodes("records/columbia_pusht", episodes)  # index.json + episodes/*.npz
episodes = read_episodes("records/columbia_pusht")  # checks SHA-256 and array shapes
```

## Every real source at a glance

What each real source can and cannot show. *Closed-loop* means policies acted on the real system and their real
outcomes are scored; *open-loop* means a model is rolled out on recorded actions and compared with what really
happened; *dynamics only* means the real data checks Modo's physics, not a policy ranking. Licences are as stated by
each source (see `DATA_PROVENANCE.md`); no downloaded dataset is committed.

| Source | Evidence type | Licence | Command | Limits |
| --- | --- | --- | --- | --- |
| Real Push-T of Diffusion Policy (Columbia, `lerobot/columbia_cairlab_pusht_real`) | Dynamics only (fitted physics, 1 s ahead); open-loop world-model error | CC BY 4.0 (the stricter of the two copies) | `scripts/real2sim/dynamics/run_all.sh`, then `benchmarks/real_pusht_track.py` | One policy's demonstrations: no ranking; T pose tracked from one camera; pusher hidden by the arm in some frames |
| Second real Push-T (`swarajgosavi/kikobot_pusht_real_v2`, SO-100 arm) | Dynamics only, open-loop replay | Apache-2.0 | `scripts/real2sim/load_kikobot_pusht.py`, then `scripts/real2sim/replay_episodes.py` | Arm joints only: tool position by forward kinematics; no T pose labels |
| Home recordings (hand-pushed T, phone) | Dynamics only (pusher path replayed in MuJoCo) | Author's own recordings | `scripts/real2sim/home/` (README there) | Hand, not a robot; one camera; box size measured by hand |
| TriFinger cube push datasets (MPI-IS) | Open-loop world-model error; outcome agreement; offline ranking of checkpoints | CC BY 4.0 | `modo_sim.real.trifinger`, `benchmarks/trifinger_sim_vs_real.py`, `benchmarks/trifinger_ope.py` | Another robot and task; real success rates of the checkpoints not yet available |
| Released TriFinger push checkpoints | The policy pool for the ranking studies above | CC BY 4.0 | `modo_sim.real.trifinger_policy` | Simulator rollouts only so far; no real per-checkpoint rates |
| Policy-ranking studies with real ground truth (`modo_sim.bench.real_results`, `modo-eval real`) | Closed-loop: real outcome per policy and start pose | Set by the lab that runs it | `modo-eval real` | No study logged yet |
| A lab's Push-T rig following the [Real Push-T Protocol](real-protocol.md) | Closed-loop ranking of Modo's policy pack | Set by the lab | the protocol's commands | Planned: needs a lab with a rig |
| MIT MCube push dataset, repeated pushes | Dynamics only: real spread of one nominal push (the verdict noise floor) | CC BY-NC-SA 4.0, not redistributed | `benchmarks/push_noise_floor.py` | Box-shaped objects; full run not done yet |
| Omnipush (250 objects) | Dynamics only: calibration transfer across shapes and mass layouts | CC BY-NC-SA 4.0, not redistributed | `benchmarks/omnipush_transfer.py` | Needs object outlines from CAD; full run not done yet |
| Language-Table real episodes | Open-loop error of the end effector under the actions | CC BY 4.0 (as listed by Open X-Embodiment) | `benchmarks/language_table_open_loop.py` | No block poses in the real data; full run not done yet |
| DROID pick-and-place | Real outcomes (success or failure) per episode | CC BY 4.0 | `modo_sim.real.droid.load_droid` | Loader only so far; outcome from folder or column, never guessed |
| Home recordings with AprilTags | Dynamics only (as above, metric poses from tags) | Contributor's own recordings | `scripts/real2sim/home/track_tags.py` | No tagged recording yet |
| ArmnetBench v0.1 | Human labels and joint trajectories | Apache-2.0 | `modo_sim.real.armnetbench.load_armnetbench` | Includes trials outside the published leaderboard |
| Any LeRobot dataset | Whatever it holds, through one column map | As stated by its card | `modo_sim.real.lerobot.load_lerobot` | Outcomes only when the dataset has a success column or a reward rule |

## `RealEpisode`

| Field | Type | Meaning |
| --- | --- | --- |
| `episode_id` | str | Unique within a record set, e.g. `columbia_pusht/0012` or `dp_a/pose03` |
| `source` | str | Dataset or study the episode comes from, e.g. `lerobot/columbia_cairlab_pusht_real` |
| `robot` | str | Robot that ran the episode, e.g. `ur5`, `so-100` |
| `task` | str | Task, e.g. `push-t` or a Modo environment id |
| `licence` | str | Licence of the source data, as stated by its card (see `DATA_PROVENANCE.md`) |
| `citation` | str | How to cite the source |
| `policy_id` | str or null | Policy that produced the episode, when known |
| `start_state_id` | str or null | Name of a start state shared by several episodes (a logged start pose) |
| `start_state` | object of number lists | Named vectors of the state at the first step, e.g. `t_pose` (x, y, yaw) and `pusher_xy` |
| `actions` | array `(steps, action_dim)` | The actions; shape `(0, 0)` for a source that logs outcomes only |
| `observations` | arrays, first axis time | Named observation streams, e.g. `t_track`, `pusher_xy`, camera frames |
| `success` | bool or null | Pass or fail |
| `final_pose` | number list or null | The object's pose at the end of the episode |
| `score` | number or null | Task score; for Push-T the final coverage of the goal, in [0, 1] |
| `rate_hz` | number or null | Rate of the actions and observations |
| `metadata` | object | Everything else of the source record (video file, tracker, operator, frame indices), as JSON |

A field the source does not give is `null`, never a guessed value.

## Files

A record set is a folder:

```
index.json
episodes/<name>.npz
```

`index.json`:

```json
{"format": "modo-real-episodes", "schema_version": 1, "converter": "...",
 "episodes": [{"episode_id": "...", "source": "...", "robot": "...", "task": "...",
               "policy_id": null, "start_state_id": null, "start_state": {"t_pose": [0.5, 0.0, 1.2]},
               "outcome": {"success": null, "final_pose": [0.52, 0.01, 0.4], "score": null},
               "rate_hz": 10.0, "licence": "...", "citation": "...", "metadata": {},
               "file": "episodes/columbia_pusht_0012.npz", "sha256": "<64 hex digits>",
               "arrays": {"actions": [167, 2], "obs/t_track": [168, 5]}}]}
```

Each `.npz` file is compressed and holds `actions` and one `obs/<name>` array per observation stream. Any keys passed to `write_episodes(folder, episodes, **info)` are stored at the top of the index. `read_episodes` refuses a record set whose `format` or `schema_version` it does not know, a file path outside the folder, and (unless `verify=False`) a file whose SHA-256 or array shapes differ from the index. `write_episodes` refuses a folder that already holds a record set and repeated episode ids.

The schema version changes whenever a field is added, removed or changes meaning.

## Converters

**Real Push-T track file.** `from_track(path, score_fn=None)` reads `real_pusht_track.npz` (`scripts/real2sim/dynamics/export_track.py`). Each dataset episode becomes one record with observations `t_track` (tracked T per frame: x, y, yaw in the robot frame, fit score, visible red pixels), `pusher_xy` and `vis_frac`; its actions are the pusher displacement from one 10 Hz frame to the next (one action fewer than frames). The track file does not store the goal, so `score` and `success` stay `null` unless `score_fn(final_pose)` is given, for example the coverage used by `scripts/real2sim/replay_episodes.py`. `to_track_arrays(episodes)` rebuilds the per-frame arrays `T`, `S`, `ep` and `vis_frac` exactly.

**Results with real ground truth.** `from_real_result(document)` reads a result file of `modo_sim.bench.real_results` and makes one outcome-only record per (policy, start pose): `score` is the real final coverage, `success` whether it reaches 0.95, and the provenance record (video, tracker and any other keys) goes to `metadata`. The world model's predictions are not real outcomes and are not copied. `to_real_outcomes(episodes, start_pose_ids)` regroups the records into the per-policy outcomes and provenance that `real_results.build` takes, so a result rebuilt from the records with the same world-model numbers has the same summary.

## Licences

A record keeps the licence and citation of its source. The real Push-T copies on Hugging Face state different licences; Modo follows the stricter, CC BY 4.0, as recorded in `DATA_PROVENANCE.md`. Record sets made from downloaded datasets are not committed to the repository.

## Sources

### TriFinger cube push (MPI-IS)

`modo_sim.real.trifinger` reads the TriFinger RL Datasets: real and simulated episodes of a three-fingered TriFinger robot pushing a cube to a goal position on the table, collected with policies of different skill. Each record is one episode (50 Hz, 750 steps).

| Dataset | Robot |
| --- | --- |
| `trifinger-cube-push-real-expert-v0`, `-real-weak-n-expert-v0`, `-real-half-expert-v0`, `-real-mixed-v0` | Real TriFinger robots |
| `trifinger-cube-push-sim-expert-v0`, `-sim-weak-n-expert-v0`, `-sim-half-expert-v0`, `-sim-mixed-v0` | The simulated TriFinger |

```
pip install "modo-sim[trifinger]"     # zarr<3 and lmdb, only to read the downloaded stores
python -c "from modo_sim.real import trifinger as tf, write_episodes; \
  write_episodes('records/trifinger_push_real_expert', \
  tf.load_zarr('~/.trifinger_rl_datasets/trifinger-cube-push-real-expert-v0.zarr', 'trifinger-cube-push-real-expert-v0'))"
```

Download the stores with the `trifinger_rl_datasets` package or from the Edmond repository; Modo does not download them. Each record keeps the 97-D flat observations as `obs` (the layout is `modo_sim.real.trifinger.PUSH_LAYOUT`: achieved goal, the last action, camera observation with the cube's 8 corner keypoints, orientation and position, desired goal, and the robot's fingertip forces, positions and velocities, joint positions, robot id, torques and velocities, in that order), the 9 joint torques as actions and the rewards as `reward`. `success` is whether the cube ends within 2 cm of the goal (the push task's success rule); `score` is empty and the final distance is in `metadata["final_goal_distance_m"]`. The image versions of the datasets are not read.

- Licence: CC BY 4.0 (DataCite record of doi:10.17617/3.DXZ7TL).
- Citation: N. Gürtler, S. Blaes, P. Kolev, F. Widmaier, M. Wuthrich, S. Bauer, B. Schölkopf and G. Martius, Benchmarking Offline Reinforcement Learning on Real-Robot Hardware, ICLR 2023; and the dataset, doi:10.17617/3.DXZ7TL.

### TriFinger push policies (released checkpoints)

`modo_sim.real.trifinger_policy` turns the released training checkpoints of the expert TriFinger policies into Modo policies, so that checkpoints from different points of training form a pool of policies of different skill.

```python
from modo_sim.real.trifinger_policy import build_pool
pool = build_pool("checkpoints/push", pattern="*push*")   # sorted by training step, with SHA-256
policy = pool[-1].load()                                   # TriFingerTorchPolicy
torques = policy(observation)                              # flat 97-D push observation -> 9 torques (N m)
```

- Where they come from: "Training checkpoints for the TriFinger Cube Push and Lift tasks", Edmond, doi:10.17617/3.JA8ZW4, CC BY 4.0 (policies trained in Isaac Gym; the expert push and lift policies of the datasets above). Download and unpack the archive yourself; Modo does not download it.
- A policy runs on CPU in float32 and clips its torques to the robot's limit of 0.397 N m per joint, as the reference policy in `trifinger-rl-example` does (`clip=False` turns this off).
- The training step is read from the file name: the last group of digits in it (`push_120000.pt` is step 120000); a file with no digits has no step and goes last. `build_pool` refuses two files with the same step, and `pool_manifest(pool)` gives name, file, step and SHA-256 rows to store with a result. `Checkpoint.load` refuses a file whose SHA-256 changed after the pool was built.
- The checkpoints are TorchScript files and need `torch.jit.load`. PyTorch 2.15 marks it as deprecated and 2.16 no longer has it; with such a version loading fails with an error that says so (`pip install "torch<2.16"`). Listing and hashing a pool works with any PyTorch.
- Citation: N. Gürtler et al., Benchmarking Offline Reinforcement Learning on Real-Robot Hardware, ICLR 2023; and the checkpoints, doi:10.17617/3.JA8ZW4.

### TriFinger push state world model

`modo_sim.real.trifinger_dynamics` learns TriFinger cube-push dynamics from a record set: an ensemble of residual MLPs (5 members by default, each on its own bootstrap sample) predicts the one-step change of the 79 dynamic values of the 97-D observation (cube position, orientation and keypoints; joint positions, velocities and torques; fingertip positions, velocities and forces) from the observation and the 9 torques. The goal, robot id, camera delay and confidence are carried, `action` becomes the torque just applied and the achieved goal follows the predicted cube, so a rollout always has a full observation. Modo's `EnsembleStateWM` is not reused because it is built for Modo's 11-D Push-T state.

```
python training/train_trifinger_dynamics.py --records records/trifinger_push_real_expert --out runs/tf_wm \
    --max-episodes 20                      # a quick subset: about 30 s on one CPU core with the defaults
python training/train_trifinger_dynamics.py --records records/trifinger_push_real_expert --out runs/tf_wm_full \
    --steps 50000                          # all episodes; done separately
```

Episodes are split into training and validation by episode (seeded, 20% validation). Training writes `OUT/resume.pt` every 200 steps; rerunning the same command after an interruption continues from it and ends with the same weights as an uninterrupted run, and a resume file from other settings or other training data is refused. The run writes `OUT/model.pt`, `OUT/history.json` (losses and the split) and `OUT/eval.json`: the cube position error in cm after 1, 10 and 50 open-loop steps (0.02, 0.2 and 1 s) with the logged torques, from a start point every 50 steps of each validation episode, next to the error of a cube that does not move.

The real cube pose comes from cameras at 10 Hz with a delay, so it changes only every few control steps in real data; the 1-step error mostly measures that, and the 10 and 50-step errors are the informative ones.

`eval.json` also has the cube's orientation error in degrees (the angle between the predicted and logged orientation) at the same horizons.

### TriFinger: first runs on Kaggle (runs 99a, 99b)

Run 99a checked that the datasets load on a Kaggle CPU machine and what they hold
(`research/results/real/trifinger/trifinger_datasets_report_kaggle_run99a.json`). The real mixed push dataset has
3,200 episodes and 2,410,084 transitions; the real expert push dataset has 3,840 episodes and 2,888,562 transitions.
Each step has 97 observation numbers and 9 action numbers. The expert push policy bundled with `trifinger_rl_example`
reached the goal in 3 of 3 episodes in the PyBullet simulator
(`trifinger_sim_bundled_expert_kaggle_run99a.json`).

Run 99b ran the 28 push training checkpoints of the released archive (Edmond, DOI 10.17617/3.JA8ZW4, CC BY 4.0) and
its final `trifinger.pt` in the PyBullet simulator, 16 episodes each with seed 0
(`research/results/real/trifinger/trifinger_sim_checkpoint_success_kaggle_run99b.json`: file name, success rate,
mean return; per-episode values in `sim_eval_kaggle_run99b/`). Success climbs from 0.06 to 0.13 for the checkpoints up to training episode 1,400, to 0.25 at 1,600,
0.69 at 1,800 and 0.88 at 2,000; from 2,200 on, 17 of 20 checkpoints succeed in 15 or 16 of 16 episodes and the
others in 11 to 14. These are the simulator's success rates for a pool of policies with a wide spread of skill: the
reference a world model trained on the real data has to rank. They are simulator numbers, not real-robot ones, and 16
episodes give each rate an uncertainty of up to about ±0.25 (95%).

### TriFinger push state world model on the real expert data (run 101e)

Run 101e converted the real expert push dataset (3,840 episodes) to records and trained the state world model of
`training/train_trifinger_dynamics.py` with PR #504's full-run command: an ensemble of 5, 50,000 steps, 3,072 training
and 768 held-out episodes (`research/results/real/trifinger/trifinger_push_state_wm_eval_kaggle_run101e.json`; model
SHA-256 `f680eb52…`, kept with the Kaggle output). Cube position error on held-out episodes, against a cube that does
not move:

| Horizon (steps at 50 Hz) | Model median (cm) | Still cube median (cm) | Model mean (cm) | Still cube mean (cm) |
| --- | --- | --- | --- | --- |
| 1 | 0.01 | 0.00 | 0.12 | 0.11 |
| 10 | 0.44 | 0.42 | 0.64 | 0.65 |
| 50 | 0.72 | 0.51 | 1.36 | 1.45 |

The model does not yet beat a still cube: its median error is slightly higher at 10 steps and clearly higher at 50,
while its mean is slightly lower at both. Part of the reason is in the data: the cube pose comes from cameras at about
10 Hz, so between camera updates the recorded pose does not move and "still" is hard to beat at short horizons. One
training seed; 11,520 to 12,288 evaluation windows per horizon.

#### Sim-trained vs real-trained [EXPERIMENTAL]

`benchmarks/trifinger_sim_vs_real.py` measures the sim-to-real gap of this world model directly. It trains one model on the simulated push episodes and one on the real ones, with the same settings and the same number of transitions, and tests both on the same held-out real episodes:

```
python benchmarks/trifinger_sim_vs_real.py train --source sim --sim-records records/trifinger_push_sim_expert \
    --real-records records/trifinger_push_real_expert --out runs/tf_sim
python benchmarks/trifinger_sim_vs_real.py train --source real --sim-records records/trifinger_push_sim_expert \
    --real-records records/trifinger_push_real_expert --out runs/tf_real
python benchmarks/trifinger_sim_vs_real.py compare runs/tf_sim/result.json runs/tf_real/result.json
```

- **Held-out episodes.** 20% of the real episodes (`--heldout-fraction`), chosen by a seeded draw over episode ids, are held out for both runs. The real-trained model never sees them.
- **Same budget.** Both sources are cut to the same number of transitions: by default the smaller of what the simulated records and the real training episodes hold, or `--transitions`. Whole episodes are taken in a seeded order and the last one is shortened to fit.
- **Scores.** Each run writes `OUT/result.json`, with `summary` and per-episode `episodes` as in a Fidelity result. It holds the cube position (cm) and orientation (degrees) error after 1, 10 and 50 open-loop steps, and outcome agreement: whether a whole-episode rollout with the logged torques ends within 2 cm of the goal, as the logged episode did.
- **Comparison.** `compare` prints both runs side by side with the gap (real-trained minus sim-trained) and refuses results with different held-out episodes or budgets.

An interrupted training continues from `OUT/resume.pt`. A full run takes as long as the training command above with the same `--steps`, once per source, and is done separately. No results are published yet.

### TriFinger push: closed-loop ranking in the model, the simulator and on the robot (#403)

`benchmarks/trifinger_ranking.py` asks the core Modo question on real data: does a world model trained on real
TriFinger transitions rank the released push checkpoints as the simulator does, and as the robot did? Every
checkpoint runs closed loop from the same start states and goals in the PyBullet push environment of
`trifinger_rl_datasets` and in the learned model (started from the simulator's first observation of the same
episode). An episode succeeds when the cube ends within 2 cm of the goal.

```bash
pip install trifinger_rl_datasets
python benchmarks/trifinger_ranking.py --checkpoints checkpoints/push --model runs/tf_real/model.pt \
    --start-states 30 --out-dir runs/trifinger_ranking --real real_rates.json
```

It writes `model_vs_sim.json`, and with `--real` also `sim_vs_real.json` and `model_vs_real.json`: per-policy
success rates, Spearman, Kendall tau-b and MMRV, with 95% start-state bootstrap intervals where both sides have
per-start-state outcomes. Real success rates are read only from a JSON file, `{"policies": {"<checkpoint>":
{"success_rate": 0.62, "episodes": 50, "source": "..."}}}`, never typed into code; no such file exists yet.
`--resume` continues from `episodes.jsonl`. No result of this script is committed yet; the full run is done
separately.
### Real noise floor: repeated pushes from the MIT push dataset (#408)

The MIT MCube push dataset (Yu et al., IROS 2016; CC BY-NC-SA 4.0, **not redistributed**: download it from the
dataset page) repeats single straight pushes many times in its `repeated_trajectory` subset. That spread is the
noise floor of a per-episode verdict on real hardware. `modo_sim.real.mit_push` reads its `.json` files (or `.h5`
with `h5py`) into `RealEpisode`s; files whose names differ only in the repetition counter (`rep=`) are repeats of
one nominal push. `benchmarks/push_noise_floor.py` compares, per nominal push, the real spread of the object's
final pose with MuJoCo replaying every repeat's own tip path, and with the first path replayed with small noise:

```bash
python benchmarks/push_noise_floor.py --data pnpushdata/repeated_trajectory --size 0.09 0.09 --noise-mm 0 0.5 1 \
    --out push_noise_floor.json
```

The object size, mass and friction are command-line settings: check them against the dataset's shape
description before a full run. No result is committed yet; the full run is done separately.

### Omnipush: does one friction calibration transfer across shapes and mass layouts? (#410)

Omnipush (Bauza et al., IROS 2019; CC BY-NC-SA 4.0) has 250 pushes of each of 250 objects built from swappable
sides and weights. **Code only: the data is not redistributed**; download it from the dataset page.
`modo_sim.real.omnipush` reads its push files (one sub-folder per object) into `RealEpisode`s, and
`benchmarks/omnipush_transfer.py` fits the friction on all object families but one, by MuJoCo replays of the
recorded tip paths, and scores the held-out family with that friction and with its own best one:

```bash
python benchmarks/omnipush_transfer.py --data omnipush/abs --families families.json \
    --footprints footprints.json --masses masses.json --out omnipush_transfer.json
```

`families.json` maps each object to a family (shape or mass layout); `footprints.json` gives each object's convex
outline in metres from the dataset's CAD files. Check the file keys (`tip_pose`, `obj_pose`) against the
downloaded files first: the loader refuses files without them. No result is committed yet.
### Language-Table real pushes: open-loop error of a state model (#411)

Language-Table (Lynch et al., 2022; Open X-Embodiment lists it under CC BY 4.0, check the dataset card) has over
400,000 real episodes of an xArm pushing blocks with a planar end effector and a 2-D delta action close to
Push-T's. **What is used and why:** the real episodes have no block poses, only images, so only the end
effector's position (`observation/effector_translation`) and the `action` are read. That still tests how the
commanded deltas become motion on real hardware (lag, limits), the part of the dynamics Modo controls through its
actuator. `modo_sim.real.language_table` reads episodes exported to `.npz` (`export_rlds_shard`, which needs
TensorFlow Datasets and is the only step that does), and `benchmarks/language_table_open_loop.py` trains a ridge
model of the end effector on one shard and reports the open-loop error after 1, 5, 10 and 25 steps on a disjoint
shard, against "does not move" and "moves exactly as commanded":

```bash
python -c "from modo_sim.real.language_table import export_rlds_shard as e; e('lt/train', 'train[:500]'); e('lt/test', 'train[500:700]')"
python benchmarks/language_table_open_loop.py --train lt/train --test lt/test --out lt_open_loop.json
```

No result is committed yet; the full run is done separately.
### Pick-and-place: a real counterpart from DROID (#419)

Modo's pick-and-place task had no real data. Candidates with per-episode outcomes that were weighed (licences as
stated by each source; check them before use):

| Dataset | Robot | Outcome labels | Licence | Why (not) chosen |
| --- | --- | --- | --- | --- |
| DROID (Khazatsky et al., RSS 2024) | Franka Panda, parallel gripper | `success/` and `failure/` folders in the raw release | CC BY 4.0 | **Chosen:** one robot, many pick-and-place episodes, failures kept |
| Google grasping (Levine et al., IJRR 2018) | several KUKA arms | grasp success per attempt | see the release | Grasps only, no placing; TFRecord images |
| RoboArena (DROID platform) | Franka Panda | success per policy evaluation | see the release | Policy evaluations, a later step once the loader exists |
| Language-Table, BridgeData V2 | xArm, WidowX | none per episode | CC BY 4.0 | No outcome labels |

`modo_sim.real.droid.load_droid` reads a local DROID copy in the LeRobot layout, keeps the pick-and-place episodes
by their task text and sets each outcome from the folder it came from (`outcome="success"` or `"failure"`), or
from a success column (`outcome="column"`). It never guesses an outcome: some conversions dropped the failure
flag, so with neither it refuses. Cite: Khazatsky, Pertsch et al., DROID, RSS 2024 (arXiv 2403.12945).
### Hand-pushed T with AprilTags (#425)

A phone, a printer and a measured T-shaped block are enough to record real pushes: `modo_sim.real.tag_track`
reads four table AprilTags (for the image-to-table homography), one on the block and one on the pusher, and
`scripts/real2sim/home/track_tags.py` writes the layout that `scripts/real2sim/home/replay.py` replays in MuJoCo
to give the block's final-pose error. The recording guide for contributors is in `scripts/real2sim/home/README.md`.
No tagged recording is committed yet.

## Scoring a world model against real outcomes: `modo-eval real`

One command rolls a world model open loop from every real start with the logged actions and compares its
imagined outcome with the real one (issue #399):

```bash
modo-eval real --world-model kit --source path/to/records --out real_result.json   # or: modo-eval --real path/to/records --world-model kit
modo-eval verify real_result.json
```

The real start (`start_state.t_pose`, `start_state.pusher_xy`) is placed in Modo's Push-T scene, the first
`context - 1` logged actions give the context frames, and the model imagines the rest; its final pose gives the
imagined coverage. The real outcome is the episode's `score`, or the coverage of its `final_pose`. The output
is a real-ground-truth result file (`modo_sim.bench.real_results`), so `modo-eval verify` and the analysis
scripts read it; `summary.per_episode` lists each episode's real and imagined outcome and whether their
verdicts agree, and `summary.episode_agreement` their share. Every policy must cover the same start poses.

Sources: a records folder (`write_episodes`). Poses must be in Modo's table frame and actions either Modo's
delta actions (`--action-units modo`) or pusher displacements in metres (`--action-units metres`, split into
`--steps-per-action` Modo steps). Sources in another frame are converted by their loader first.
`tests/test_real_eval.py` checks the command on episodes recorded in MuJoCo, where the physics oracle must
reproduce every outcome.

## Friction calibration from real pushes: `modo-calibrate`

`modo-calibrate` answers "why trust the simulator?" with a number (issue #409): it replays real pushes in
MuJoCo from their real starts with their logged pusher motion, fits the block's friction so the simulated final
poses match the real ones, and reports the error on held-out pushes next to the spread of repeated real pushes.

```bash
modo-calibrate --source path/to/records --out calibration.json
modo-calibrate --source path/to/records --params sliding torsional contact --env-id ModoPushL-v0
```

Parameters are fitted as factors on the scene's own values: `sliding` (frictionloss of the block's x and y
joints), `torsional` (of its yaw joint) and optionally `contact` (pusher-block friction coefficient). Any planar
pushing task works, so rectangular and polygonal blocks alike. The report has the fitted factors and absolute
values, the training and held-out final-pose errors (median position in cm and yaw in degrees) with default and
fitted friction, and `real_repeat_spread`: the median distance of repeated pushes (same `start_state_id` and
`policy_id`) from their mean, the floor no simulator can beat. Episodes need `start_state`, actions and
`final_pose` in Modo's table frame. `tests/test_calibrate.py` makes pushes in MuJoCo with known friction and
checks that the fit recovers it.

## The real Push-T track

`benchmarks/real_pusht_track.py` scores a world model on real pushes: the real Push-T dataset of Diffusion Policy (`lerobot/columbia_cairlab_pusht_real`, 136 episodes at 10 Hz), with the T tracked from the camera. For every held-out window in which the T moves, the world model sees Modo renders of the real state at the window's start, receives the real pusher motion as actions, and its T pose after 1 s and 3 s is compared with the tracked real T. The same windows are scored for three references stored in the track file: a T that never moves (`still`), Modo's default physics (`default`) and Modo's physics fitted to the training episodes (`fitted`).

```
python scripts/real2sim/dynamics/export_track.py           # once, after run_all.sh steps 1-8: writes real_pusht_track.npz
MUJOCO_GL=egl python benchmarks/real_pusht_track.py --world-model path/to/wm.pt \
    --track $MODO_REAL_DIR/real_pusht_track.npz --out real_pusht_track_result.json
```

**Fixed split.** The scored windows all start in 40 held-out episodes, listed with the SHA-256 of the list in `benchmarks/splits/real_pusht_heldout.json` (made by the split rule of `scripts/real2sim/dynamics/segments.py`). The script refuses a list whose hash does not match and a track file with a window outside the held-out episodes or running past the end of its episode, so every result is scored on the same episodes. A different list can be passed with `--heldout`.

**Result file.** Laid out like Fidelity results:

| Field | Meaning |
| --- | --- |
| `summary` | `world_model`, `track` and `track_sha256`, `heldout_sha256`, and per horizon (`1s`, `3s`): number of windows and episodes, then for `world_model` and `ref_still`, `ref_default`, `ref_fitted` the median and mean position error (cm), median yaw error (deg) and `ci95` intervals |
| `leaderboard` | One row: the median T position error at 1 s and 3 s of the world model and the three references, with intervals |
| `windows` | One row per scored window: horizon, start frame `k`, episode, and position (cm) and yaw (deg) error of the world model and of each reference |
| `1s`, `3s` | The summaries in the layout the script wrote before, for older readers |

The intervals are 95% percentile bootstrap intervals that resample held-out episodes with all their windows (1000 resamples, `--n-boot`), since windows from one episode are not independent; every entry uses the same resamples, and the world model's interval of `minus_fitted_pos_cm` is for its difference to the fitted physics. `--max-windows N` scores only the first N windows per horizon, for a quick check; the summary records it.

## A start state from a photo [EXPERIMENTAL]

`modo_sim.real.photo_start` starts a Modo episode from a photo of a real T on a table. Mark four or more table points in the photo whose positions in Modo's frame you know (metres, origin at the centre of the goal T), for example the corners of a sheet of paper laid on the goal. Three steps turn the photo into a start state:

- **Rectify.** `rectify` maps the photo onto Modo's overhead camera with the homography those points give.
- **Recolour.** `recolour` paints the real T's and pusher's colours in Modo's, because the standard pose reader finds them by colour.
- **Read.** `start_pose` reads the T (and the pusher, or takes `pusher_xy`) with that reader. It returns the state for `env.reset(options={"start_pose": ...})`.

```
python examples/start_from_photo.py --photo table.jpg --point 412,630=-0.105,-0.1485 ... --t-color 30,110,200 \
    --pusher-xy 0 -0.25 --out start.json --preview start.png
python examples/start_from_photo.py --self-test 20      # error of the chain on rendered frames with known poses
```

`error_report` (`--self-test`) renders random start states, shows each through a random camera tilt, then rectifies and reads it, and reports the T position, T yaw and pusher errors. The check covers the geometry and the reader, not a real camera:

- **Parallax.** The rectification is exact for points on the table, but a real T's top is 4 cm above it and a tilted camera sees it shifted. A photo taken from close to straight above keeps this small.
- **Size and colour.** A T of another size than Modo's is read as Modo's T, and colours close to the table's cannot be separated by `recolour`.

### Scores with the fixed split (run 102c)

Run 102c scored four world models on run 62's track file with the fixed held-out split, episode-bootstrap intervals
and quality checks in report mode (`research/results/real/real_pusht_track_heldout_*_kaggle_run102c.json`). Median
error of the T position on held-out windows, cm (95% interval):

| Predictor | 1 s | 3 s |
| --- | --- | --- |
| T that does not move | 4.24 [3.60, 4.78] | 4.65 [3.80, 5.57] |
| kit World Model v0 | 2.95 [2.50, 3.26] | 4.40 [4.06, 4.72] |
| headline 20%-expert model, seed 0 | 3.09 [2.62, 3.59] | 3.54 [2.95, 4.12] |
| headline 20%-expert model, seed 1 | 3.03 [2.60, 3.69] | 3.53 [2.88, 4.01] |
| headline 20%-expert model, seed 2 | 3.19 [2.67, 3.58] | 3.40 [2.73, 4.21] |
| Modo physics, default parameters | 1.11 [0.94, 1.32] | 1.29 [1.13, 1.56] |
| Modo physics, fitted parameters | 0.50 [0.43, 0.57] | 0.50 [0.46, 0.59] |

Every world model beats a still T, the headline models also at 3 s, but none comes near Modo's physics, which is
2 to 3 times more accurate at 1 s even with default parameters. The quality checks flag 12 of the 136 episodes (9 with
more than 20% of frames without a confident pose, 3 with missing values); report mode keeps their windows. 379
windows at 1 s over 40 held-out episodes.

## Quality checks

Real episodes contain tracking failures and timing faults that would silently change a score. `modo_sim.real.quality` checks every `RealEpisode` the same way, whatever its source, and reports per episode:

| Check | What it finds |
| --- | --- |
| `nan` | A non-finite value in the actions or any observation stream |
| `timestamp_order` | Timestamps (or a `frame_index` stream) that do not increase |
| `missing_frames` | A step longer than 1.5 nominal steps, or a jump in `frame_index` |
| `uneven_timestamps` | Steps more than 25% longer or shorter than the nominal step |
| `pose_jump` | The tracked object moving faster than 1 m/s or turning faster than two turns a second between two steps |
| `tracking_dropout` | More than 20% of the steps without a confident pose |

Timestamps come from a `timestamp` observation stream in seconds; without one, the episode's `rate_hz` is assumed and the timing checks that need timestamps are skipped. Steps without a confident pose are left out of the pose-jump check. The thresholds are in `modo_sim.real.quality.Limits`.

```python
from modo_sim.real import quality
reports = quality.check_episodes(episodes, pose="t_track")
keep, excluded = quality.split_flagged(episodes, reports)    # excluded: {episode_id: [reasons]}
```

The real Push-T track runs these checks on every episode of the track file, with the track's confidence rule (fit score at least 0.95 and at least 60% of the T visible). `--quality report` (the default) records the flagged episodes and their reasons in `summary.quality` and scores every window; `--quality exclude` also leaves out the windows of flagged episodes and lists them in `summary.quality.excluded_dataset_episodes`; `--quality off` skips the checks.

## Any LeRobot dataset

`modo_sim.real.lerobot` reads a local copy of a real dataset in the LeRobot layout (v2: one parquet file per episode; v3: several episodes per file plus `meta/episodes`) into `RealEpisode` records, with a small column mapping instead of new code for each dataset. A mapping file for the real Push-T dataset of Diffusion Policy:

```json
{"source": "lerobot/columbia_cairlab_pusht_real", "robot": "ur5", "task": "push-t",
 "licence": "CC BY 4.0", "citation": "Chi et al., Diffusion Policy, RSS 2023",
 "state": "observation.state", "action": "action", "reward": "next.reward"}
```

```python
from modo_sim.real.lerobot import ColumnMap, load_lerobot
from modo_sim.real import write_episodes
episodes = load_lerobot("path/to/local/copy", ColumnMap.from_json("mapping.json"))
write_episodes("records/columbia_pusht_lerobot", episodes)
```

`state` becomes the observation stream `state` and `action` the actions; `timestamp`, `frame_index` and `reward` are kept as streams when present, and each column listed in `extra` as a stream of its own. The episode's `success` comes from a boolean column named in `success` (its last value, or any value with `"success_rule": "any"`), or from `"reward_success_threshold"` applied to the final reward; otherwise it stays empty. Only states and actions are read: `load_lerobot(..., videos=True)` adds where each episode's frames are in the dataset's video files (path and time range) without decoding them. Nothing is downloaded; fetch the dataset first, for example with `huggingface_hub.snapshot_download`.

## ArmnetBench v0.1

Install pandas and pyarrow. Download only `meta/` and `data/` from either of these
Apache-2.0 datasets. The links pin the revisions used for the episode counts below.

- [armnet/armnetbench_v01_lerobot_so101](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_so101/tree/1db69c82b589c7172ee31a6b8f7ef58d1fc2c663) (single arm)
- [armnet/armnetbench_v01_lerobot_bimanual_so101](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_bimanual_so101/tree/c4841758bd3fd8a7144105930c16c9aa2b4e6920) (two arms)

Cite Selvaraj, Uttini and Kuosmanen, [ArmnetBench v0.1](https://arxiv.org/abs/2607.24481) (2026).

```python
from modo_sim.real.armnetbench import load_armnetbench

runs = load_armnetbench("path/to/single-arm", task="Put the eye drops on the shelf")
for run in runs:
    print(run.policy_id, run.metadata["policy_type"], run.metadata["success_class"])
```

Each `RealEpisode` has joint positions in `observations["state"]` and commands in `actions`.
The loader opens no video files. `videos=True` adds file paths and timestamps only.
The optional task filter matches the exact instruction. `policy_id` identifies the checkpoint.
Only `successful` sets `success=True`. The original label distinguishes `suboptimal` from `failure`.

### Which episodes are included?

The two releases contain 3,118 **policy runs** by default. The [project page](https://armnet-dev.github.io/armnetbench-v0.1/)
also reports 3,118 **core episodes**, which counts 2,518 policy runs plus 600 teleoperated
demonstrations. Use `include_demos=True` for all 3,718 episodes across both releases.

| Release | Demos | Default runs | Other checkpoints | Inferred repeats | Paper candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single arm | 400 | 2,099 | 300 | 120 | 1,679 |
| Two arms | 200 | 1,019 | 120 | 60 | 839 |

```python
single = load_armnetbench("path/to/single-arm", paper_candidate=True)
both = load_armnetbench("path/to/bimanual", paper_candidate=True)
assert (len(single), len(both)) == (1679, 839)
```

**This is a reconstruction.** The release has no core membership flag. The filter uses fixed
episode IDs and checks the episode table against the pinned revision before applying them.
It sets `metadata["paper_candidate"]` on each record. It can narrow a task or episode selection
and cannot be combined with demos. For an author-supplied list, use `episodes=ids` alone
on each release. Indices restart at zero.

The first 420 exclusions use checkpoints absent from the dataset cards' core lists.
Each batch spans 30 consecutive IDs. Single-arm MolmoAct 2 batches start at
`105, 410, 760, 1050, 1400, 1689, 2009, 2299` and ACT batches at `640, 1280`.
Bimanual MolmoAct 2 batches start at `90, 380, 729, 1019`.

Seven task and checkpoint pairs still exceed 30 runs. The remaining 180 exclusions are
**inferred**. The table gives inclusive ranges within each release.

| Release | Policy | Task | Available IDs | Inferred exclusions |
| --- | --- | --- | --- | --- |
| Single arm | SmolVLA | Ring insertion | 60–104 | 75–89 |
| Single arm | SmolVLA | Block stacking | 365–409 | 365–379 |
| Single arm | SmolVLA | Tool insertion | 700–759 | 700–729 |
| Single arm | SmolVLA | Eye drops to shelf | 1340–1399 | 1340–1369 |
| Single arm | ACT | Cable clipping | 1919–1978 | 1919–1948 |
| Two arms | ACT | Towel folding | 609–668 | 609–638 |
| Two arms | SmolVLA | Towel folding | 669–728 | 669–698 |

We kept the last 30 IDs in each pair except ring insertion. There we kept 60–74 and
90–104 to match the published success count. Both 29-run pairs remain intact.
[Tables 5 and 6](https://arxiv.org/html/2607.24481v1#S5) informed the reconstruction,
so agreement with them cannot independently verify the episode IDs. Other selections
can match the same totals. Label comparisons as reconstructed until the authors confirm the IDs.

## Start states matched to real data

Modo draws its start states uniformly: the block anywhere within 16 cm of the goal at any angle, the pusher anywhere clear of it. The real Push-T episodes start from their own distribution. `modo_sim.real.start_states` fits that distribution and `benchmarks/start_distribution.py` asks whether the physics ranking of a pool changes when the simulated starts look like the real ones.

```
python benchmarks/start_distribution.py fit --track $MODO_REAL_DIR/real_pusht_track.npz --n 30 \
    --out benchmarks/splits/real_matched_starts.json
python benchmarks/start_distribution.py rank --starts benchmarks/splits/real_matched_starts.json \
    --policies kit/policies/dp_pusht_state_step{10000,30000,50000,70000,90000}.pt --expert-eps 0 0.25 0.5 \
    --uniform-seeds 30 --out-dir runs/start_distribution
```

- **Real starts.** The first confident frame of each real episode (fit score at least 0.95 and at least 60% of the T visible), in Modo's frame: relative to the goal T, rotated by the goal's yaw and divided by the real T's scale. The goal is not recorded in the dataset, so it is the median final pose of the episodes unless `--goal` gives it.
- **Sampler.** A smoothed bootstrap (a Gaussian kernel density estimate): a real start plus Gaussian noise with Scott's-rule bandwidth per dimension, with the yaw wrapped, kept only if Modo could start there (block within 25 cm of the goal, pusher within the workspace and clear of the block by Modo's own spawn clearance).
- **Start list.** `fit` writes the drawn starts with ids from 800000, a range of their own away from the dev seeds (200000-599999) and the locked test seeds (900000 and up), and the SHA-256 of the poses; `rank` refuses a list whose hash does not match.
- **Ranking.** Each policy runs from every uniform start (the benchmark's seeds from 200000) and every real-matched start, with Modo's physics (position actions, 150 steps). `OUT_DIR/start_distribution.json` has each policy's mean final coverage on both sets, the Spearman and Kendall tau-b between the two rankings and the policies that change rank. Every finished episode is appended to `OUT_DIR/episodes.jsonl`, and a rerun skips those already there.

An environment starts from a given pose with `env.reset(seed=..., options={"start_pose": {"t_x": ..., "t_y": ..., "t_yaw": ..., "pusher_x": ..., "pusher_y": ...}})`, the block and the pusher at rest; without the option, reset is unchanged.

## Camera realism for pixel world models

Pixel world models are scored on clean renders; real cameras add exposure changes, motion blur, sensor noise and JPEG artefacts. `modo_sim.real.camera.CameraModel` applies them to a render, in that order, deterministically for a given seed:

![A clean Modo render beside the same frame through a camera model.](https://raw.githubusercontent.com/CLICKPCLICK/modo-sim/main/docs/assets/camera_before_after.png)

*Left: a clean render of the benchmark's first start state. Right: the same frame through a camera model with illustrative parameters (gain 0.9, offset 12, 3-pixel blur at 30 degrees, noise 6 grey levels, JPEG quality 40), not one fitted to a real camera. Made with `python benchmarks/camera_model.py preview --example --out docs/assets/camera_before_after.png`.*

```
python benchmarks/camera_model.py fit --frames path/to/real_pusht_video.mp4 --out camera_pusht.json
python benchmarks/camera_model.py preview --camera camera_pusht.json --out camera_before_after.png
modo-eval --world-model wm.pt --camera camera_pusht.json --out result_camera.json
```

`fit` reads real frames (a folder of images or a video, centre-cropped and resized to the renders' 128 x 128) and clean renders of the benchmark's start states, and matches image statistics, since the two show different scenes: brightness and contrast give the exposure; blur length, noise and JPEG quality are searched together for the closest sharpness (at full and half resolution), noise estimate (Immerkaer's method, per colour channel) and 8 x 8 blockiness. The blur's direction is not fitted (horizontal by default). The file stores the model and the statistics of the real frames, the clean renders and the renders through the fitted camera.

With `--camera` (also `python -m modo_sim.bench.fidelity --camera` and `run_benchmark(..., camera=...)`), the world model receives its context frames through the camera; each start state always gets the same augmentation, because it is seeded by the frames themselves. Physics, policies and the ground truth are unchanged. The result's `summary.world_model` ends in `+camera` and `summary.camera` records the parameters. World models that read true states (the oracles) are unaffected.

## Actuator model

Real pushers do not reach commanded positions exactly: they carry out part of a command, late, smoothed, and with noise. `modo_sim.real.actuator` models this per axis, with `u_t` the commanded displacement and `y_t` the achieved one:

```
y_t = a * y_{t-1} + (1 - a) * g * u_{t-d} + e_t,    e_t ~ N(0, sigma^2)
```

with gain `g`, delay `d` (whole steps), first-order lag `a` (time constant `-dt / ln a`) and noise `sigma`. `fit` finds them by least squares for each delay and keeps the physically sensible fit (positive command coefficient, `0 <= a < 1`) with the smallest residual; `ActuatorModel.at_rate` converts a model to another step rate with the delay and time constant kept in seconds.

```
python benchmarks/actuator_model.py fit --dataset path/to/columbia_cairlab_pusht_real --out actuator_pusht.json
python benchmarks/actuator_model.py rank --model actuator_pusht.json \
    --policies kit/policies/dp_pusht_state_step{10000,30000,50000,70000,90000}.pt --expert-eps 0 0.25 0.5 \
    --seeds 30 --out-dir runs/actuator_model
```

`fit` reads a local copy of the real Push-T dataset with `modo_sim.real.lerobot`, pairs each frame's commanded pusher displacement (`action[:2]`) with the achieved one (the change of `observation.state[:2]` to the next frame), and stores the model at the data's 10 Hz and at Modo's 50 Hz. `rank` runs each policy from the benchmark's start states with Modo's ideal pusher and with the fitted actuator, and writes mean final coverages, Spearman and Kendall tau-b between the two rankings, and the policies that change rank; every finished episode goes to `OUT_DIR/episodes.jsonl` and a rerun skips it.

An environment applies a model with `gym.make("ModoPushT-v0", actuator=model.at_rate(50).to_dict())`: the commanded displacement of the pusher target goes through the model and the target moves by the achieved displacement (noise from the environment's seeded generator). Without `actuator`, the environment is unchanged.
