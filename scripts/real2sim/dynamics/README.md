# Real Push-T dynamics check

How close is Modo's physics, and a Modo world model, to a real robot pushing a real T?

The data is the real Push-T dataset of Diffusion Policy (Columbia; 136 episodes, 27,808 frames at 10 Hz,
LeRobot copy `lerobot/columbia_cairlab_pusht_real`). It records the pusher position, not the T, so the
T pose is measured from the fixed camera:

1. `fetch_and_decode.py`: download the data, decode the camera, find the table.
2. `detect_pusher.py`: find the rod tip in the image; a RANSAC homography maps the recorded pusher
   positions (robot frame) onto it.
3. `calibrate.py`: full pinhole camera (focal length, pose) from that homography.
4. `fit_t_size.py`: size of the real T relative to Modo's T, and its height, from 40 unoccluded frames.
5. `track_t.py`: T pose (x, y, yaw) in every frame by fitting the projected 3D T to the red mask;
   pixels hidden by the arm or rod are ignored.
6. `measure.py`: rod diameter; visible fraction of every tracked T.
7. `segments.py`: 1 s and 3 s windows whose start and end frames are well tracked; 30% of the episodes are
   held out for testing.
8. `fit_physics.py`: the real pusher path is replayed in Modo's MuJoCo scene (rails removed, real rod size)
   and the T's sliding and turning resistance and the contact friction are fitted on training episodes.
9. `evaluate.py`: errors on held-out episodes for a T that never moves, Modo's default physics and the
   fitted physics.
10. `world_model_on_real.py`: World Model v0 receives Modo renders of the real state and the real pusher
    motion as actions, and its predicted T is compared with the real one.

11. `background.py`: a clean photo of the table (per-pixel median of the frames where neither the T nor the arm covers that pixel).
12. `twin.py`: an image twin of the real camera: the table photo, the 3D T and the rod drawn with the calibrated camera, with
    face colours learned from real frames. `twin_gap.py` measures how close it is to the real frames.
13. `sim2real_pose.py`: a small CNN that reads the T pose from one image is trained only on twin images (with and without
    randomised lighting, blur, noise, shadows and arm-like occluders) and tested on real frames of held-out episodes. A
    reference model is trained the same way on real frames.

14. `calib_refine.py`: finer camera calibration. Focal length, principal point and two radial-distortion terms are fitted; for
    each candidate the camera pose follows from the pusher-tip detections, and the candidate is scored by how well the 3D T's
    silhouette fits the real red mask on clean training-episode frames (each frame's T pose re-fitted).
15. `twin2.py`: image twin v2. Refined camera; each face colour varies smoothly over the image (lighting and lens fall-off);
    anti-aliased edges; a soft contact shadow. Fitted on training episodes, compared with v1 on held-out episodes.
16. `arm.py` and `sim2real_arm.py`: the robot arm in the twin. The arm's image is set almost entirely by the pusher tip, so for
    a twin render the arm, rod and their shadow are cut out of the training-episode frame whose tip was nearest and laid over
    the render. The pose CNN is retrained with these images and tested on the same real frames as step 13.

What this cannot measure: no new robot runs exist, so how real policies rank in the real world is not tested here.

Run everything with `bash scripts/real2sim/dynamics/run_all.sh` (CPU only, about 4 hours, 7 GB of disk; 8 GB RAM is enough with one pose network per process).
Results: `research/results/real/real_pusht_dynamics.json`.

## Per-episode replay outcomes: `scripts/real2sim/replay_episodes.py`

A standalone tool for the first step of a real-data track. It takes the pusher path of each real episode from the
LeRobot parquet (no video download) and the T poses from `t_track.npy` (step 5) or a CSV, replays the path open loop
in Modo's scene without rails, and writes one JSON line per episode with the real and the replayed final coverage of
the goal outline, plus a summary line. The input and output formats are in its docstring; it writes no result files
unless you give it `--out`.

    python scripts/real2sim/replay_episodes.py --poses $MODO_REAL_DIR/t_track.npy --scale-file $MODO_REAL_DIR/s_h.npy --out real_replay.jsonl

## Fitted parameters with intervals: `benchmarks/physics_intervals.py` [EXPERIMENTAL]

`fit_physics.py` gives one value per parameter. `benchmarks/physics_intervals.py fit` reruns the same fit on bootstrap resamples of the training episodes. It uses the same objective, start, optimiser settings and segment subset. Each resample draws episodes with replacement and keeps all their segments, so segments of one episode stay together. The script writes each parameter's point estimate, bootstrap median and percentile interval to a result file. It also writes the two ratios `fl_yaw / fl_xy` and `damp_yaw / damp_xy`, which the data identify better than the absolute values. `report` prints a table and `plot` draws each interval relative to its point estimate.

    MODO_REAL_DIR=runs/real_pusht_lerobot python benchmarks/physics_intervals.py fit --boot 50 --out physics_intervals.json
    python benchmarks/physics_intervals.py report physics_intervals.json
    python benchmarks/physics_intervals.py plot physics_intervals.json --out physics_intervals.png

Each bootstrap fit costs as much as one run of `fit_physics.py` (up to 160 objective evaluations on up to 500 segments), so 50 replicates are done separately. Replicates are kept in `<out>.partial.json`, and an interrupted run continues from there and gives the same result. The bootstrap draws are fixed by `--seed`. Mass is not a separate parameter: it enters only through the sliding and turning resistances. No results are committed yet; the file is written by the script, not by hand.
