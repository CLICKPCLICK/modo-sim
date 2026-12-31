# Home Push-T check: a hand-pushed box filmed with a phone

Two recordings exist. The second (the main one) uses a round plastic rod (7.4 mm across) held in a
gloved hand and a measured box (bar 13.2 x 4 cm, stem 14 x 4 cm below it), 12 clips, portrait video. The
first used a flat wooden stick and an unmeasured box; it is kept as a first attempt.

Second recording:

    python scripts/real2sim/home/decode.py videos2/*.mp4 --out runs/home_pusht2
    python scripts/real2sim/home/track.py --frames-dir runs/home_pusht2 --pusher teal --dims-cm 13.2 4 14 4 --fit-template
    python scripts/real2sim/home/track.py --frames-dir runs/home_pusht2 --pusher teal
    python scripts/real2sim/home/replay.py --frames-dir runs/home_pusht2 --min-iou 0.85 --tip-radius 0.0037 \
        --out research/results/real/home_pusht_round_dynamics.json

Tracking fits a T prism (footprint, top face scaled for perspective, side walls) to the red mask; bright
colourless pixels (glare on the box's tape) neither reward nor punish the fit.

First recording (flat stick):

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

## Recording with AprilTags (contributor guide)

Markers make a home recording precise without any colour tuning, and the camera need not look straight down.
Anyone with a phone, a printer and a T-shaped block can contribute a data set this way.

**You need:** six AprilTags of the 36h11 family (ids 0 to 3 for the table, 10 for the block, 20 for the pusher),
printed at the same size (about 4 cm including the white border), a T-shaped block you have measured (bar length
and width, stem length and width, in cm), a rod or pen as the pusher, and a phone on a stand above the table.

1. **Table tags.** Tape tags 0 to 3 flat near the four corners of the area. Measure each tag centre's position in
   metres from one point of the table, with x to the right and y away from you, and write them in `tags.json`.
2. **Block tag.** Stick tag 10 flat on top of the T with its printed x axis along the bar. Measure where its centre
   sits relative to the bar's centre (stem along -y) and write that as `block_offset` (metres).
3. **Pusher tag.** Stick tag 20 on top of the pusher, centred over its tip. Keep the pusher short: a tag 10 cm
   above the table and 30 cm from the image centre is off by about 3 cm if the phone is 1 m up.
4. **Film.** Phone 0.8 to 1.2 m above the table, all six tags in view, good light without glare on the tags. Push
   the T slowly with the rod upright, 15 to 40 s per clip, and let go between pushes.
5. **Run** the three commands below and send the `clipNN_track.npz` files, `template.json` and `tags.json` (no
   video needed), with a note of the surface the T slides on.

```bash
python scripts/real2sim/home/decode.py videos/*.mp4 --out runs/home_tags
python scripts/real2sim/home/track_tags.py --frames-dir runs/home_tags --setup tags.json --dims-cm 13.2 4 14 4
python scripts/real2sim/home/replay.py --frames-dir runs/home_tags --tip-radius 0.0037 --out home_tags_dynamics.json
```

`tags.json` example:

```json
{"table_xy": {"0": [-0.25, -0.2], "1": [0.25, -0.2], "2": [0.25, 0.2], "3": [-0.25, 0.2]},
 "block_offset": [0.0, -0.03], "block_yaw_offset": 0.0}
```

The tracker (`modo_sim.real.tag_track`) writes the same per-clip layout as the markerless tracker, so `replay.py`
replays the pusher path in Modo's MuJoCo scene and reports the block's pose error after 1 s against the tracked
one. A frame where a tag is hidden is left out.
