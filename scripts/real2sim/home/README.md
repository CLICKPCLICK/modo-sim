# Home Push-T check: a hand-pushed box filmed with a phone

A second real setup, built at home without a robot: a red T-shaped cardboard box on white paper, pushed
by hand with a flat wooden stick (once with a finger), filmed from above with a phone (848x478, 30 fps,
11 distinct clips, 15-34 s each). No markers are used.

1. `decode.py`: videos to 10 Hz frame arrays (byte-identical videos decoded once).
2. `track.py --fit-template`: bar and stem sizes of the box in pixels, fitted to clean frames.
3. `track.py`: per clip, the camera-height scale; per frame, the block pose by fitting the T template to
   the red mask (IoU), and the pusher point nearest the block (tan mask).
4. `replay.py`: 1 s windows in which the pusher stays near the block without jumps and touches it; the
   pusher path is replayed in Modo's scene (rails removed, the box's T shape, a thin round pusher); a
   block that does not move, Modo's default physics and physics fitted on other clips (four folds, two
   test clips each) are compared with the tracked block after 1 s.

Limits: the box's absolute size is not measured, so its bar is set to Modo's 18 cm and errors are also
given as a fraction of the bar length; the flat stick pushes along a line, while Modo's pusher is round,
so pushes near a corner turn the simulated block more than the real one; three clips with strong glare
and a different camera height are left out (median IoU 0.55-0.64). A round pusher (a pen held upright or
a bottle cap) and a measured box would remove the first two limits.

    python scripts/real2sim/home/decode.py videos/*.mp4 --out runs/home_pusht
    python scripts/real2sim/home/track.py --frames-dir runs/home_pusht --fit-template
    python scripts/real2sim/home/track.py --frames-dir runs/home_pusht
    python scripts/real2sim/home/replay.py --frames-dir runs/home_pusht --out research/results/real/home_pusht_dynamics.json
