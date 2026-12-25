# ModoArmPushT-v0 [EXPERIMENTAL]: first local report

`scripts/eval_arm.py --seeds 50` on a local 2-core CPU, dev start states 200000-200049, file `arm_report_dev50.json`.

| Measure | Result |
| --- | --- |
| Scripted expert through the IK (`ArmPushTExpert`), 300 steps | success 0.04 (2 of 50: seeds 200013 and 200046); mean final coverage 0.42 (quartiles 0.25, 0.37, 0.64) |
| Tip tracking error (commanded target to measured arm tip, after each of 14,730 steps) | mean 0.28 mm, median 0.22 mm, 95th percentile 0.62 mm, max 13.9 mm |
| Headless steps per second, random actions | 627 for ModoArmPushT-v0, 4,008 for ModoPushT-v0 (same machine; other jobs were running, so treat as rough) |

**Why the expert fails.** The inverse kinematics and the servos track the commanded tip closely, but the
pusher's step response is not Push-T's. In Push-T the pusher's drive target jumps to the commanded position at
once; here the tool's mount follows the arm's tip, which reaches the target over several physics substeps. Under
the same 40 random actions from one start state, without touching the block, the pusher ends up 1.3 cm (mean,
max 2.4 cm) from where Push-T's pusher is. The Push-T scripted expert plans with Push-T's dynamics, executes
its plans step by step, and is therefore off by about that much, which is enough to miss the T's edges.
Earlier designs tried locally were worse: a stiff tip with no compliance launched the block (peak block speed
2 to 4 times Push-T's), and a planner without the tool's compliance failed even with perfect tracking.

**Next steps (not done):** plan on a model of the arm's own step response (or re-tune the expert's waypoint
following for it), or train policies on the arm task directly. Until then this is an environment for
experiments, not a benchmark track, and no Fidelity results are claimed for it.
