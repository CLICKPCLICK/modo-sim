#!/usr/bin/env bash
# Real Push-T -> Modo: calibrate, track the T, replay the real pusher in MuJoCo, fit the physics, test World Model v0.
# CPU only; about 25 minutes and 7 GB of disk. Run from the repository root.
set -euo pipefail
export MODO_REAL_DIR=${MODO_REAL_DIR:-runs/real_pusht_lerobot}
export MUJOCO_GL=${MUJOCO_GL:-egl}
P=scripts/real2sim/dynamics
python $P/fetch_and_decode.py
python $P/detect_pusher.py
python $P/calibrate.py
python $P/fit_t_size.py
python $P/track_t.py
python $P/measure.py
python $P/segments.py
python $P/fit_physics.py
python $P/evaluate.py
python $P/world_model_on_real.py 10
python $P/world_model_on_real.py 30
python $P/plot.py
python $P/background.py
python $P/twin.py
python $P/twin_gap.py
python $P/sim2real_pose.py
python $P/calib_refine.py
python $P/twin2.py --fit --eval
python $P/sim2real_arm.py 12000 10 twin_randomised_arm
python $P/sim2real_arm.py 12000 10 twin2_randomised_arm
