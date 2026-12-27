# Real episodes: the record format

Real robot data enters Modo from several places: the real Push-T dataset of Diffusion Policy (`scripts/real2sim/`, `benchmarks/real_pusht_track.py`), policy-ranking studies with real ground truth (`modo_sim.bench.real_results`) and home recordings. `modo_sim.real.records` gives all of them one record type, `RealEpisode`, so that every analysis reads real data the same way whatever its source.

```python
from modo_sim.real import from_track, read_episodes, write_episodes

episodes = from_track("real_pusht_track.npz")       # one RealEpisode per dataset episode
write_episodes("records/columbia_pusht", episodes)  # index.json + episodes/*.npz
episodes = read_episodes("records/columbia_pusht")  # checks SHA-256 and array shapes
```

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
