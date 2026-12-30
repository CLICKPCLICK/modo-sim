# Tutorial: build your own task

This walkthrough adds a new pushing task, **MyPushBar-v0**: push a straight bar onto its target. It uses the task
template in [`examples/task_template/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/examples/task_template),
which has everything a task needs in two files. You do not need to read the rest of the code base.

A Modo pushing task has four parts:

| Part | In the template | What you change |
| --- | --- | --- |
| Scene | `push_bar.xml` | the block's and the target's boxes |
| Environment class | `PushBarEnv` in `push_bar.py` | usually nothing; it is Push-T's environment with your scene |
| Success rule | `SUCCESS_COVERAGE = 0.90` | how much of the target the block must cover |
| Scripted expert | `make_expert` | usually nothing; Push-T's planner reads the block from the physics |

## 1. Copy the template

```bash
cp -r examples/task_template my_task
cd my_task
```

Rename `push_bar.py`, `push_bar.xml`, the class and `ENV_ID` as you like. Below, the names stay as they are.

## 2. Edit the scene

`push_bar.xml` is Push-T's scene (`modo_sim/physics/assets/push_t.xml`) with four lines changed, marked `EDIT`:

- the block is two boxes named `t_block_bar` and `t_block_stem` inside the body `t_block`;
- the target is two boxes named `target_bar` and `target_stem` inside the body `target_t`.

Keep these names: the physics backend reads them to compute coverage, and the scripted expert reads them to plan.
In the template the two boxes sit end to end, so the block is a bar 20 cm long and 4.4 cm wide:

```xml
<geom name="t_block_bar"  type="box" pos="-0.05 0 0" size="0.05 0.022 0.020" .../>
<geom name="t_block_stem" type="box" pos="0.05 0 0"  size="0.05 0.022 0.020" .../>
```

`size` gives half-lengths in metres. Give the target the same boxes as the block (with a height of 0.001) so a
perfect push covers it fully. Keep the block's density and friction unless the new physics is the point of your task.

## 3. The environment class and the success rule

```python
SUCCESS_COVERAGE = 0.90

class PushBarEnv(ModoPushTEnv):
    def __init__(self, **kwargs):
        kwargs.setdefault("success_coverage", SUCCESS_COVERAGE)
        kwargs.setdefault("xml_path", str(SCENE))
        super().__init__(**kwargs)
```

Everything else comes from Push-T: the 11-number state, the actions, the reset distribution, the reward and the
`coverage` in `info`. A bar looks the same when it is turned by 180 degrees, so the template lowers the success
threshold from 0.95 to 0.90; pick the threshold your shape needs.

## 4. Register it

```python
register(id="MyPushBar-v0", entry_point="push_bar:PushBarEnv", max_episode_steps=300,
         kwargs={"xml_path": str(SCENE)})
```

Passing `xml_path` in the registration lets Modo's tools (`modo_sim.env.scene_path`, the benchmark) find the
scene. Importing `push_bar` registers the task.

## 5. Check that it works

```python
import gymnasium as gym
import push_bar

env = gym.make("MyPushBar-v0", obs_mode="state")
obs, _ = env.reset(seed=0)
expert = push_bar.make_expert(env)
for t in range(300):
    obs, reward, terminated, truncated, info = env.step(expert(obs))
    if terminated or truncated:
        break
print(t, info["coverage"])    # the expert covers the target within a few seconds
```

## 6. Run a short oracle fidelity job

The oracle world model replays physics, so this checks the whole benchmark path on your task in under a minute:

```python
from modo_sim.bench.fidelity import run_benchmark

res = run_benchmark("oracle", env_id="MyPushBar-v0", expert_eps=(0.0, 0.5), seeds=2, horizon=30,
                    bootstrap=0)
print(res["summary"]["spearman"])
```

With so few start states the numbers mean little; the point is that the run completes. For a real study use the
benchmark's usual sizes (30 or more start states) and your own world model.

`tests/test_task_template.py` runs steps 4 to 6 in CI, so the template keeps working as Modo changes.

## 7. Share it

Open an issue or a pull request with your scene and class. A task that joins Modo itself goes to
`modo_sim/physics/assets/` and `modo_sim/env/__init__.py`, gets a section in [Tasks](../tasks.md), and its
definition is frozen once results are published (see CONTRIBUTING).
