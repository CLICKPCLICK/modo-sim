<!-- Generated with the notebook notebooks/modo_tutorial_score_your_world_model.ipynb; keep them identical (tests/test_tutorial.py). -->

# Tutorial: score your own world model in 15 minutes (CPU)

From install to a checked result file. You write a small world model that reads the scene from camera frames
(no privileged simulator states, so it is a model the leaderboard would accept), check its interface, run the
Fidelity Benchmark on a small pool, save the result file and verify it with `modo-eval verify`.

Everything runs on a laptop CPU. The model is deliberately simple; the point is the workflow, not the score.

## 0. Install

```bash
pip install "modo-sim[train]"
```

On a headless Linux machine set `MUJOCO_GL=egl` (Modo does this for you when it can).

```python
import json
import os
from pathlib import Path
import sys

if sys.platform.startswith("linux"):   # EGL is a Linux backend; Windows and macOS use their own default
    os.environ.setdefault("MUJOCO_GL", "egl")
# MODO_TUTORIAL_SMOKE=1 (set by the test suite) shrinks the run to a few seconds; the steps are the same.
SMOKE = os.environ.get("MODO_TUTORIAL_SMOKE") == "1"
WORK = Path(os.environ.get("MODO_TUTORIAL_DIR", "modo_tutorial"))
WORK.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK))
```

## 1. A world model in two methods

`reset(frames, actions)` receives the first camera frames and returns the pose in each of them; `step(action)` imagines
one 20 ms step and returns the next pose. A pose is 6 numbers: pusher x, y, block x, y (metres) and the cosine
and sine of the block's yaw.

This model reads the poses from the context frames with Modo's standard pose reader, moves the pusher by the
commanded delta (an action of 1 is 2 cm), and drags the block along when the pusher touches it. It never turns
the block.

```python
MODEL = '''
import numpy as np

from modo_sim.bench.pose_reader import read_pose
from modo_sim.bench.world_model_api import WorldModelAPI


class DragModel(WorldModelAPI):
    """Pusher by dead reckoning; the block moves with the pusher when they are within 6 cm."""

    name, context = "tutorial_drag", 2

    def reset(self, frames, actions, states=None):
        poses = np.stack([read_pose(np.asarray(f)) for f in frames]).astype(np.float32)
        self.pose = poses[-1].copy()
        return poses

    def step(self, action):
        p = self.pose
        move = np.clip(np.asarray(action, np.float32), -1, 1) * 0.02
        p[0:2] = np.clip(p[0:2] + move, -0.3, 0.3)
        if np.linalg.norm(p[0:2] - p[2:4]) < 0.06:
            p[2:4] = p[2:4] + move
        return p.copy()
'''
(WORK / "tutorial_wm.py").write_text(MODEL)
SPEC = "tutorial_wm:DragModel"
```

## 2. Check the interface

`check` runs the model on a few episodes and reports anything the benchmark would refuse (wrong shapes, NaN,
privileged access) before you spend time on a full run.

```python
from modo_sim.bench.check import check

report = check(SPEC, episodes=1 if SMOKE else 2, steps=5 if SMOKE else 20)
print("interface check passed:", report["ok"])
for line in report["errors"] + report["warnings"]:
    print(" ", line)
assert report["ok"]
```

## 3. Run the benchmark and save the result file

The pool is the scripted planner at three noise levels plus the `random` and `hold` references. Each policy
runs from the same start states in MuJoCo physics (the ground truth) and inside your model. The result file has
the same layout as `modo-eval --out` writes.

```python
from modo_sim.bench.fidelity import run_benchmark

pool = dict(expert_eps=(0.0, 0.5) if SMOKE else (0.0, 0.25, 0.5), seeds=2 if SMOKE else 5,
            horizon=20 if SMOKE else 150, bootstrap=50 if SMOKE else 200, gt_cache=str(WORK / "gt_cache"),
            verbose=False)
result = run_benchmark(SPEC, **pool)
out = WORK / "result_tutorial_drag.json"
out.write_text(json.dumps(result, indent=2))
s = result["summary"]
print(f"saved {out}")
print(f"Spearman {s['spearman']:.2f}   MMRV {s['mmrv']:.3f}   mean |gap| {s['mean_abs_gap']:.3f}")
for row in result["policies"]:
    print(f"  {row['policy']:16s} physics {row['gt_final_coverage']:.2f}   model {row['wm_final_coverage']:.2f}")
```

## 4. Verify the result file

`modo-eval verify` recomputes the summary from the per-start-state data in the file and exits with 1 on any
mismatch. Every result file on the leaderboard passes this check.

```python
from modo_sim.bench.verify import main as verify

code = verify([str(out)])
print("verify exit code:", code)
assert code == 0
```

## 5. How to read it, and what next

- **Spearman** 1 means the model orders the policies exactly as physics does; **MMRV** is how much true score
  its worst ordering mistake costs (0 is perfect); the **gap** is how far imagined scores are from true ones.
- A few start states give noisy numbers. Leaderboard tracks use 30 to 80; run one from the command line:

```bash
modo-eval --world-model tutorial_wm:DragModel --track quick --out result_quick.json
modo-eval verify result_quick.json
```

- Packaging your model for others: [Plugins](../plugins.md). The full interface: [World model API](../world-model.md).
- Lab notebooks in `notebooks/` go further (training a model, reading the metrics in depth).
