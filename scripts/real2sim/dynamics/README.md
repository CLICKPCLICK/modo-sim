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

Run everything with `bash scripts/real2sim/dynamics/run_all.sh` (CPU only, about 1 hour, 7 GB of disk).
Results: `results/real_pusht_dynamics.json`.
