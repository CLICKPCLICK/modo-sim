# Tasks

To add a task of your own, follow [Tutorial: build your own task](tutorials/new-task.md).

## Gallery

The reset frame (seed 0) of every registered task, drawn by `MUJOCO_GL=egl python examples/task_gallery.py`:

| | | | |
| --- | --- | --- | --- |
| ![A T-shaped block and its target sit on the table at reset.](assets/tasks/ModoPushT-v0.png) | ![An L-shaped block and its target sit on the table at reset.](assets/tasks/ModoPushL-v0.png) | ![A T-shaped block sits between fixed posts at reset.](assets/tasks/ModoPushTPosts-v0.png) | ![A T-shaped block and its target appear in the contact-rich scene at reset.](assets/tasks/ModoPushTContact-v0.png) |
| `ModoPushT-v0` | `ModoPushL-v0` | `ModoPushTPosts-v0` | `ModoPushTContact-v0` |
| ![A T-shaped block and target sit between two colored friction patches.](assets/tasks/ModoPushTPatches-v0.png) | ![An articulated robot arm holds a pusher beside a T-shaped block and target.](assets/tasks/ModoArmPushT-v0.png) | ![An articulated robot arm reaches toward a target in the air.](assets/tasks/ModoArmReach-v0.png) | ![A generated polyomino block and matching target sit on the table.](assets/tasks/ModoPushShape-v0.png) |
| `ModoPushTPatches-v0` | `ModoArmPushT-v0` | `ModoArmReach-v0` | `ModoPushShape-v0` |
| ![A T-shaped block sits in front of a narrow insertion slot.](assets/tasks/ModoInsert-v0.png) | ![Two T-shaped blocks and two targets sit on the table at reset.](assets/tasks/ModoPushTwo-v0.png) | ![A U-shaped block and its target sit on the table at reset.](assets/tasks/ModoPushU-v0.png) | ![A T-shaped block and its randomly placed target sit on the table at reset.](assets/tasks/ModoPushTGoal-v0.png) |
| `ModoInsert-v0` | `ModoPushTwo-v0` | `ModoPushU-v0` | `ModoPushTGoal-v0` |
| ![A gripper, cube and raised platform sit on the table at reset.](assets/tasks/ModoPickPlace-v0.png) | ![A gripper, cube and raised platform sit on the table at reset.](assets/tasks/ModoPickPlace-v1.png) |
| `ModoPickPlace-v0` | `ModoPickPlace-v1` |

## Task definition: ModoPushT-v0

| Item | Value |
| --- | --- |
| Action | `Box(-1, 1, (2,))`. `action_mode="delta"` (default): pusher move, 1.0 = 0.02 m per step. `action_mode="position"`: absolute pusher target, [-1, 1] spans the workspace (&plusmn;0.315 m) |
| Control rate | 50 Hz (10 physics substeps of 2 ms) |
| Episode length | 300 steps (6 s simulated) |
| Block friction | the block's joints have Coulomb friction and damping, so it stops within a few millimetres after a gentle push ends |
| Observation, `state` | 11 values: pusher x, y, vx, vy; T x, y, cos yaw, sin yaw, vx, vy, yaw rate |
| Observation, `rgb_state` | the state plus a 128 x 128 RGB image from an overhead camera |
| Reward | minus T-to-target distance, plus an orientation bonus in [0, 0.5], plus 10 on success |
| Success | the block covers at least 95% of the target area (`success_coverage=0.95`, adjustable) |
| Extra metrics in `info` | `coverage` (share of the target area covered by the block) and `iou` |

Exact observation and action spaces of every environment, with units and bounds: [Observation and action spaces](env-spaces.md).

Success uses the same coverage rule as most Push-T benchmarks. For scale: a block shifted 1 cm, or turned about 9 degrees, from the target covers under 90% of it. Pass `success_coverage=0.9` to `gym.make` for an easier variant.

### Friction depends on direction

The block's sliding friction is applied per joint (`frictionloss` on `t_x`, `t_y` and `t_yaw` in `push_t.xml`). The block sits 2 mm above the table and never touches it, so this joint friction and damping are all the resistance it meets. Each axis is braked separately, so a diagonal push meets more total friction than a push along an axis. Launched from rest at 0.3 m/s with zero yaw, the block slides 0.61 cm along the x or y axis and 0.47 cm at 45 degrees, about 22% less (`scripts/plot_friction_directions.py`):

![Line plot of T-block sliding distance for different launch directions.](assets/friction_directions.png)

What this means for results: the effect is a few millimetres per push and the same in physics for every policy and world model, so it does not bias the Fidelity Benchmark. It matters when you compare Modo with a simulator that uses isotropic (direction-independent) friction, such as the original 2-D Push-T: the same pushes move the block slightly differently along the diagonals. Existing environments keep this friction model so stored results stay valid.

## Second task: ModoPushL-v0

![A scripted expert solves the L-block pushing task.](assets/demo_rollout_pushl.gif)

Same API, actions, 11-D state, reward and success rule as Push-T. The block is an L made of the same two boxes as the T (same area), with the short arm moved to one end, so it is asymmetric and turns differently when pushed. Every tool takes `--env-id ModoPushL-v0`:

```bash
python training/generate_dataset.py --env-id ModoPushL-v0 --policy expert --episodes 600 --out data/pushl_expert
python training/train_diffusion.py --env-id ModoPushL-v0 --data data/pushl_expert
python benchmarks/fidelity.py --env-id ModoPushL-v0 --world-model oracle --policies runs/pushl_dp/dp_pushl_step*.pt
```

First results, all on a laptop-class CPU (2 cores):

| What | Result |
| --- | --- |
| Scripted expert (`PushTExpert`, unchanged) | solves 593 of 600 seeds (99%) within 300 steps; median 152 steps |
| Diffusion Policy (small, 21k steps, 593 demos) | 22% success, 0.69 final coverage on 50 unseen seeds (the same recipe reaches 48% on Push-T with 958 demos and 30k steps) |
| World Model v0 (400 random episodes) | T-block error 0.35 / 0.82 / 4.0 cm at 1 / 10 / 50 steps (Push-T: 0.35 / 0.78 / 2.65) |

Fidelity Benchmark v0.1 on Push-L: 7 Diffusion Policy checkpoints (3k to 21k steps) plus `random` and `hold`, 20 seeds. The random-data world model was trained with three dynamics seeds (same autoencoder), mean ± std; the mixed-data model is one run:

| Metric | Random data (n=3) | Random + 25% expert (n=1) | Physics oracle | Frozen world |
| --- | --- | --- | --- | --- |
| Spearman | 0.88 ± 0.01 | 0.90 | 0.98 | -0.57 |
| MMRV (lower is better) | **0.064 ± 0.013** | 0.086 | 0.007 | 0.230 |
| Mean absolute coverage gap | **0.102 ± 0.010** | 0.115 | 0.013 | 0.197 |
| Diffusion Policy replay error, 50 / 100 steps, cm | 5.0 ± 0.2 / 10.2 ± 0.3 | 4.5 / 10.5 | 0.0 / 0.1 | 10.0 / 14.3 |

The world model's ranking carries over to the second task at the Push-T level (Spearman 0.88 ± 0.01 here, 0.87 ± 0.01 on Push-T with the same recipe), but its scoring bias is larger (coverage gap 0.10 vs 0.03 for the oracle) and it drifts faster on the L. As on Push-T, adding expert data lowers short-term replay error and does not improve ranking. The oracle ceiling is higher here (0.98 vs 0.94) because these 9 policies are more spread out in quality. **Mixed families on Push-L.** Adding the scripted expert at eps = 0, 0.25 and 0.5 to the 9 policies above (12 policies, 20 seeds, random-data model seed 0) breaks the world model's ranking: Spearman 0.71 and MMRV 0.27, against 0.99 and 0.006 for the oracle. It scores the clean expert at 0.34 coverage against 0.95 in physics, while it under-rates the Diffusion Policies by about 0.1. The family-dependent bias seen at GPU scale on Push-T is much larger for this small CPU model on the L. Files: `research/results/push_l/fidelity_pushl_mixed_families_*.json`.

Files: `research/results/push_l/fidelity_pushl_cpu_*.json` (`wm`, `wm_s1`, `wm_s2` are the three random-data seeds), `research/results/push_l/world_model_pushl_cpu_*.json`, `research/results/push_l/diffusion_policy_pushl_cpu_eval.json`.

**Push-L at GPU scale (Kaggle runs 17, 21, 22, 31, 33 and 34).** GPU world models (2,500 Push-L episodes, autoencoder from scratch, 30k dynamics steps) repair the broken mixed-family ranking. On a 10-policy pool (5 Push-L Diffusion Policy checkpoints from 20k to 100k steps, the planner at eps = 0, 0.25 and 0.5, `random`, `hold`; 30 start states), three dynamics seeds per model give, as mean ± std: random data, Spearman 0.94 ± 0.03 and MMRV 0.036 ± 0.027; 20% expert data, 0.97 ± 0.01 and 0.016 ± 0.021. The physics oracle scores 0.94 and 0.013 on the same pool. The oracle is not at 1.00 here; the likely reason is that four of the five Diffusion Policy checkpoints score within about 0.05 coverage of each other in physics, so a second physics run (0.66 to 0.80 for them) already reorders them. The clean planner is still under-rated, and more so than the first seed showed: the random-data models score it 0.86, 0.66 and 0.66 (mean coverage gap 0.09 ± 0.05), the 20% expert models 0.80, 0.81 and 0.76 (gap 0.04 ± 0.01), against 0.95 in physics and 0.34 for the small CPU model. On Push-L, expert data mainly makes the scores steadier across seeds and closer to physics; the ranking is good with both. Seed-1 models (run 22) reach T-block error 1.43 and 1.61 cm at 50 steps on held-out random episodes, seed-2 models (run 31) 1.50 and 1.86 cm. Files: `research/results/push_l/fidelity_pushl_gpu_*.json`, `research/results/push_t/kaggle_run22_wm_eval.json`, `research/results/push_t/kaggle_run31_wm_eval.json`.

## Third task: ModoPushTPosts-v0

![A scripted expert solves the T-block pushing task among fixed posts.](assets/demo_rollout_pusht_posts.gif)

Push-T with four fixed posts (radius 2 cm) at 17 cm from the target, one on each side. The block and the pusher never start inside or within 1 cm of a post; otherwise the API, 11-D state, actions, reward and success rule are the same as Push-T (the posts are static, so they are not in the state). The block now meets two kinds of contact: the pusher, and the posts, which it slides along, pivots around or gets wedged between. Every tool takes `--env-id ModoPushTPosts-v0`:

```bash
python training/generate_dataset.py --env-id ModoPushTPosts-v0 --policy expert --episodes 600 --out data/posts_expert
python benchmarks/fidelity.py --env-id ModoPushTPosts-v0 --world-model oracle --expert-eps 0 0.25 0.5
```

The same scripted expert, which solves 49 of 50 Push-T seeds, solves **33 of 50** seeds here within 300 steps (median 221 steps when solved, mean final coverage 0.86). The block touches a post in 39 of the 50 episodes. In the failures the block is either almost placed (coverage near 0.88) while the pusher catches on a post, or pinned between posts where no push frees it. Adding the posts changes nothing for the other tasks: Push-T and Push-L start from exactly the same states as before. File: `research/results/posts/pusht_posts_expert_eval.json`.

**Posts datasets (Kaggle run 25).** 600 expert episodes (300 steps max, 128×128 images, 1.05 GB) with success rate 0.57 and mean contact fraction 0.175, and 2,500 random episodes (200 steps max, 3.7 GB, no successes, mean contact fraction 0.26). These are the training data for posts-task world models. File: `research/results/posts/posts_datasets_kaggle_run25.json`.

**First policy and world models on the posts task (Kaggle run 27).** A state-based Diffusion Policy trained for 100k steps on 343 expert episodes (68,572 windows) succeeds on **42%** of 50 unseen seeds (mean final coverage 0.76), against 66% for the scripted expert it imitates; on Push-T the same recipe reaches 92%. World models with the Push-L GPU recipe (about 100 to 107 minutes each on a T4) predict the T-block with 0.44 to 0.49 cm error after 10 steps and 2.0 to 2.6 cm after 50 steps: 0.44 and 2.3 cm (random data only) and 0.49 and 2.3 cm (20% expert episodes) for training seed 0 (Kaggle run 26b), 0.49 and 2.6 cm and 0.47 and 2.0 cm for seed 1 (run 27). All four models are on Hugging Face as [`clickpclick/modo-posts-world-models`](https://huggingface.co/clickpclick/modo-posts-world-models). On the posts mixed-family track (Kaggle run 28: 10 policies, 30 seeds) the physics oracle reaches Spearman 0.92, the 20%-expert world models 0.73 and 0.61, and the random-data models 0.52 and 0.54; see the [leaderboard](benchmark/leaderboard.md). Files: `research/results/posts/fidelity_posts_kaggle_run28.json`, `research/results/posts/posts_policy_and_world_models_seed1_kaggle_run27.json`, `research/results/posts/posts_world_models_seed0_kaggle_run26b.json`.

## Push-T with a robot arm: ModoArmPushT-v0 [EXPERIMENTAL]

Push-T driven by an SO-ARM100 arm (The Robot Studio; MJCF from MuJoCo Menagerie, Apache-2.0, files and licence in `modo_sim/physics/assets/so_arm100/`). The action space is Push-T's (planar pusher deltas, 2 cm per step); the environment turns the commanded position into joint targets with damped least-squares inverse kinematics, and the arm's position servos follow them. Two simplifications, both in `scripts/make_arm_scene.py`: the arm's lengths are scaled by 1.75 so that its tip reaches the whole 63 × 63 cm pusher workspace (at real size it reaches about 48 cm from its base), and the pusher is a tool on a compliant mount at the arm's tip, pulled towards it by Push-T's own 800 N/m drive; the arm's links do not collide. In a local check on 50 dev start states the tip tracked the commanded position to 0.28 mm on average (95th percentile 0.62 mm), but the Push-T scripted expert, driven through the arm, solved only 2 of 50: the arm's step response differs from Push-T's pusher by about 1.3 cm under the same actions, and the expert's plans assume Push-T's. Details: `arm_results/README.md` on the branch that added the task.

Whether the arm changes the benchmark's answers is checked by `benchmarks/cross_embodiment.py`. It runs the Fidelity Benchmark on the same policy pool and start states on `ModoPushT-v0` and on `ModoArmPushT-v0`, then reports two things against the pusher-only task: how the physics ranking changes (Spearman, Kendall tau-b, and which policies move rank), and the world model's ranking agreement and verdicts on each task. Each task's result is kept and reused when the command runs again, and an interrupted task resumes with `--resume`. `--world-model oracle` compares the two tasks' physics alone. The full run costs about two mixed-pool Fidelity runs, the arm task being the slower one. No results are published yet.

```
python benchmarks/cross_embodiment.py --world-model kit/world_model/wm.pt --policies kit/policies/*.pt \
    --expert-eps 0 0.25 0.5 --seeds 30 --out-dir runs/cross_embodiment
```

## Reaching with a robot arm: ModoArmReach-v0 [EXPERIMENTAL]

The SO-ARM100 arm of `ModoArmPushT-v0` (MuJoCo Menagerie, Apache-2.0) on its own, without the block: move the arm's tip to a random target with joint position control. The action changes the five joint position targets (1.0 = 0.05 rad per 20 ms step); the observation is the joint positions and velocities, the tip position and the target position (16 numbers). Every target is reachable (drawn from a random joint configuration) and lies above the table. The reward is minus the tip-to-target distance, and the episode ends when the tip is within 2 cm. `modo_sim.env.arm_reach.ArmReachExpert` is a scripted controller (inverse kinematics on the tip position). This is an exploratory task for learning with an articulated arm, not part of the benchmark.

```python
import gymnasium as gym
import modo_sim
from modo_sim.env.arm_reach import ArmReachExpert

env = gym.make("ModoArmReach-v0")
obs, info = env.reset(seed=0)
expert = ArmReachExpert(env.unwrapped)
while True:
    obs, reward, terminated, truncated, info = env.step(expert(obs))
    if terminated or truncated:
        break
print(info["is_success"], info["distance"])
```

## Generated shapes: ModoPushShape-v0 [EXPERIMENTAL]

Push-T with a block of generated shape: `gym.make("ModoPushShape-v0", shape_seed=k)` builds a connected polyomino of 4 to 6 square cells (5 cm each) from `k`, by a random walk that adds cells next to the shape. The block and the target are that shape, centred on its centre of area, with Push-T's thickness, density and friction; the scene is written once per shape to `~/.cache/modo-sim/shapes` (or under `$MODO_CACHE`). The 11-number state, actions, reset, reward and coverage success rule are Push-T's, and the scripted expert plans for any shape unchanged because it reads the block's boxes from the backend. Training on some shape seeds and testing on others is a controlled study of how policies and world models generalise to unseen geometry. No benchmark track or results exist for it yet.

## Your own object from a mesh: ModoPushMesh [EXPERIMENTAL]

Real objects are not T-shaped. `modo_sim.env.push_mesh` builds a pushing task from an STL or OBJ mesh (for example a 3D scan of a lab's object) with its mass and friction, so Modo can be matched to that object:

```
python benchmarks/mesh_task.py example --out box_10x5x4cm.stl                   # a 10 x 5 x 4 cm box, in metres
python benchmarks/mesh_task.py build box_10x5x4cm.stl --out tasks/box --mass 0.2 --target 0 0 0
python benchmarks/mesh_task.py check tasks/box --episodes 20                    # scripted expert, written to tasks/box/check.json
```

```python
import gymnasium as gym
from modo_sim.env.push_mesh import register_mesh_task

env = gym.make(register_mesh_task("tasks/box"), obs_mode="state")   # "ModoPushMesh-Box10X5X4Cm-v0"
```

`build` writes a task folder: `scene.xml` (Push-T's scene with the T replaced by the object and the target zone by its outline), `object.stl` (the mesh in metres, centred on the outline's centre of area and standing on the table) and `task.json` (the mesh's SHA-256 and scale, mass, friction, collision model, outline, target and success rule). A file in millimetres needs `--scale 0.001`; objects wider than 30 cm are rejected because they do not fit Push-T's table.

- **Collision.** A convex mesh collides as itself (`hull`; MuJoCo collides meshes through their convex hull). A mesh that is not convex (volume under 97% of its hull's) is split into convex pieces with CoACD when it is installed (`pip install coacd`, optional; `pieces`), and otherwise collides as its outline's rectangles extruded to its height (`footprint`; exact for prisms, an approximation for other shapes). `--collision` picks one. The object is always drawn as the mesh.
- **Physics.** `--mass` (kg) is spread over the collision geometry by volume. Pusher contact friction is Push-T's 0.3 (`--contact-friction`). Table friction follows Push-T's model, friction loss on the block's planar joints: `--table-friction` times the weight on each slide, and on the yaw joint that force times the outline's mean distance from its centre, scaled so the T gets Push-T's values. The default table friction is Push-T's ratio of slide friction loss to the T's weight, so a T of the T's mass behaves like Push-T.
- **Outline.** The object seen from above, on a 5 mm grid (`--resolution`), stored as non-overlapping rectangles that the backend reads as the block's boxes. Coverage, spawn clearance and the scripted expert (`PushTExpert`) therefore work unchanged.
- **Success.** By pose error, not coverage: the outline's centre within 1.5 cm of the target (`--position-tol`) and the yaw within 10 degrees (`--yaw-tol-deg`). The yaw error counts the outline's rotational symmetry, so a box also matches after half a turn and a square after a quarter turn. `info` adds `position_error` and `yaw_error`; `coverage` and `iou` are still reported.

State, actions, reset and reward are Push-T's (the completion bonus follows the pose rule). The expert's own cost does not know about symmetry, so it does less well on nearly square outlines; `check` measures it on a given task. No benchmark track or results exist for mesh tasks yet.

## Peg insertion: ModoInsert-v0 [EXPERIMENTAL]

Planar peg insertion with the Push-T block: the T's stem is the peg and its bar the head. A slot south of the table centre has two fixed walls 5.2 cm apart, which leaves 4 mm of clearance on each side of the 4.4 cm stem. The slot runs from its entrance at y = -10 cm to the south rail, with a funnel from the entrance out to &plusmn;10 cm at y = -4 cm, where the bar stops. `info["insertion_depth"]` is how far the stem's tip is past the entrance (metres, 0 while the tip is outside the slot's width). An episode succeeds at 5 cm (`success_depth`); the target drawn on the table is the inserted pose, and `coverage` is measured against it. Starts are drawn from the reset seed: the block within 5 cm of the slot's axis, 8 to 15 cm north of the centre, turned at most 0.3 rad, and the pusher behind it. State, actions and rendering are Push-T's; the scene is `modo_sim/physics/assets/insert.xml`. `InsertExpert` (in `modo_sim/env/insert.py`) presses on the top of the bar, off centre to turn the stem, and lets the funnel align it. Tight clearances are where learned dynamics usually fail; no benchmark track or results exist for this task yet.

Insertion pools have two scripted policy families, so a world model's ranking can be checked for bias towards one family:

- `("insertctl", eps)` is the expert's feedback controller: it presses at the point the block's yaw gives.
- `("spiral", eps)` presses while a spiral search sweeps the pressing point from side to side around that point. The sweep widens over the first second to 3 cm each side, with a period of 1.2 s; `modo_sim.env.insert.spiral_offset` gives the details.

Both replace a step's action with a random one with probability `eps`, and their names are `insertctl_eps<eps>` and `spiral_eps<eps>`. `benchmarks/insert_policy_table.py --eps 0 0.25 0.5 --seeds 20 --out insert_policies.json` runs both families with the physics oracle on the benchmark's start states and prints their success rates.

## Two blocks: ModoPushTwo-v0 [EXPERIMENTAL]

Push-T with a second T block (same shape, mass and friction, drawn purple) and a second target (drawn orange): the first target sits 13 cm left of the table centre, the second 13 cm right, and an episode succeeds when each block covers at least 95% of its own target. The pusher, actions and control rate are Push-T's; episodes last up to 600 steps. The first block and the pusher are drawn exactly as in Push-T, then the second block from the same reset seed, at least 26 cm from the first and clear of the pusher. The state has 18 values (pusher x, y, vx, vy, then x, y, cos yaw, sin yaw, vx, vy, yaw rate for each block); `info` adds `coverage1`, `coverage2` and their mean as `coverage`. The scene is `modo_sim/physics/assets/push_two.xml`. `PushTwoExpert` (in `modo_sim/env/push_two.py`) pushes the blocks one after the other with the Push-T scripted expert; it does not plan around the block it is not working on, so it fails when a push knocks into it. Multi-object contact is where learned dynamics usually break; no benchmark track or results exist for this task yet.

## A fourth push shape: ModoPushU-v0

![A scripted expert solves the U-block pushing task.](assets/demo_rollout_pushu.gif)

The same push task with a U-shaped block: a base bar (18 × 4.4 cm) and two arms (4.4 × 6.6 cm), the same total area as the T (137.3 cm²). The API, 11-D state, actions, reward and success rule are those of Push-T; the scene is `modo_sim/physics/assets/push_u.xml`. Tools take `--env-id ModoPushU-v0`. The scripted expert solved 20 of 20 seeds (100000 to 100019) within 300 steps in a local check, and seed 0 in 204 steps. The U tests whether world-model results hold for a block with a concave side, where the pusher can get inside the shape. Adding it changes nothing for the other tasks: the backend reads extra block boxes only when a scene has them, and Push-T and Push-L keep their two boxes (golden physics tests pass). No benchmark results exist for it yet.

Benchmark track: `modo-eval --track pushu --world-model <your model>` scores a world model on a Push-U pool of 10 policies: four behaviour-cloning snapshots (5, 20, 60 and 200 training epochs) trained on scripted-expert demonstrations of the U, the scripted planner at noise 0, 0.25, 0.5 and 0.75, and the random and hold references, from 30 dev start states. The behaviour-cloning policies are not downloaded: on the first run `modo_sim.bench.pushu_pool` collects 40 expert demonstrations from training start states and trains them on one CPU thread with a fixed seed, then caches them in `~/.cache/modo-sim/pushu_pool`. This is not a leaderboard track.

## Contact-rich variant: ModoPushTContact-v0 [EXPERIMENTAL]

Push-T with a richer contact model: elliptic friction cones (`impratio` 10) and `condim` 4 on the block and the pusher, so the block's contacts with the pusher and the rails also resist spinning about the contact normal (torsional coefficient 0.02). As in Push-T, the block sits 2 mm above the table and never touches it, so there is no block/table contact. Everything else, including the spaces, reward and success rule, is Push-T's; the scene is `modo_sim/physics/assets/push_t_contact.xml` and Push-T itself is unchanged. Tools take `--env-id ModoPushTContact-v0`; `scripts/eval_expert.py` measures the scripted expert's success on it, and `training/make_contact_dataset.py` writes expert and random episodes in the Push-T dataset format. No benchmark results exist for it yet.

## Friction patches: ModoPushTPatches-v0 [EXPERIMENTAL]

Push-T on a table with two friction patches, so a world model has to infer contact that changes across the table. In Modo the block slides on its joints' friction (`frictionloss` on `t_x`, `t_y` and `t_yaw`), not on table contact: as in Push-T, it sits 2 mm above the table. Before every control step, `MujocoBackend` scales those three values by the mean patch factor over a grid of points on the block's footprint (113 for the T). The factor is 1 off the patches.

| Patch | Region (m) | Factor | Colour in the image |
|---|---|---|---|
| `friction_patch_high` | x from -0.30 to -0.14, y from -0.30 to 0.30 | 3.0 | rubber brown (west) |
| `friction_patch_low` | x from 0.14 to 0.30, y from -0.30 to 0.30 | 0.25 | sand yellow (east) |

The target sits between the patches, and the patches are drawn on the table, so image models can see them. The spaces, the 11-number state, the reward and the success rule are Push-T's. The scene is `modo_sim/physics/assets/push_t_patches.xml`, and the factors are its custom numerics. Push-T and every other scene are unchanged. Because the change lives in the backend, physics ground truth, the physics oracle and the scripted planner all see the patches. The held-out CEM planner steps MuJoCo directly and plans without them.

Tools take `--env-id ModoPushTPatches-v0`. `modo-eval` offers the `quick` and `mixed` planner tracks and `--track patches` (6 policies, 30 start states), all marked experimental. They are not leaderboard tracks, and no benchmark results exist yet.

In a local check (`scripts/eval_expert.py`, dev start states 200000 to 200049, at most 300 steps), the scripted expert solved 49 of 50, with mean final coverage 0.962 and a median of 138 steps when solved. Push-T on the same start states: 49 of 50, 0.965 and 141 steps. In 15 of the first 20 of those episodes the block was over a patch at some step; in 14 it started on one.

## Random goal: ModoPushTGoal-v0

Push-T with the target drawn at every reset from the reset seed: its centre uniformly within 12 cm of the table centre and its yaw uniformly over a full turn, drawn again while the block already covers more than 30% of it. The target is drawn in the camera image as usual and its pose is in `info["target_pose"]` (x, y in metres, yaw in radians); the 11-number state, spaces, reward and success rule are Push-T's. It asks whether a policy or world model that has seen only the centred goal generalises to new goals. `PushTExpert` reads the target from the scene, so it needs no change: in a local check it solved 49 of 50 dev start states (200000 to 200049) within 300 steps, mean final coverage 0.966.

## Fourth task: ModoPickPlace-v1 (grasping)

A two-finger gripper must lift a 4 cm cube onto a 3 cm high platform. Because the platform is raised, pushing the cube is not enough: the gripper has to grasp, lift, carry and release it.

| | |
| --- | --- |
| Action | `Box(-1, 1, (4,))`: hand moves `action[:3]` x 1 cm per step; `action[3]` sets the gripper (-1 closed, +1 open) |
| State | 13 values: hand xyz, finger opening, cube xyz, cube quaternion, platform xy |
| Episode | 250 steps (the benchmark scores 100) |
| Success | the cube rests on the platform and the gripper has let go |
| Benchmark score | success rate (primary). Success in `ModoPickPlace-v1`: cube resting on the platform and fingers at least 3 cm open. `progress` (the share of the start distance between the cube and its resting place that is gone) is kept as a secondary diagnostic |

```python
import gymnasium as gym
import modo_sim.env
from modo_sim.env.pick_place import PickPlaceExpert

env = gym.make("ModoPickPlace-v1")
obs, info = env.reset(seed=0)
expert = PickPlaceExpert()
for _ in range(100):
    obs, reward, done, truncated, info = env.step(expert(obs["state"]))
print(info["is_success"], info["progress"])
```

The scripted expert places the cube on 30 of 30 start states. With a share of random actions its success drops (100% at 10%, 47% at 25%, 0% at 50%, 30 start states, within 250 steps), which gives the Fidelity Benchmark a spread of policies. The benchmark pool adds three other behaviours: `early_drop` (lets go while moving, above the platform edge), `push_only` (shoves the cube without lifting it) and `random` / `hold`.

Training data: `training/collect_pick_place.py` (random play pulled towards the cube, or the expert). World models: `training/train_world_model.py --task pick_place`. Benchmark: `python -m modo_sim.bench.pick_place_fidelity --world-model wm.pt`.

First success-based results (`pick_place_v1`, 80 start states, one seed per model, run 76): world models trained with 20% expert data rank the 8 policies with Spearman 0.96 and 0.95 (256-wide), MMRV 0; a model trained on random play only reaches 0.28, because it imagines almost no successful places. Tables: [`research/results/pick_place/README.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/results/pick_place/README.md).

`ModoPickPlace-v0` (0.8.0) counted a cube as released as soon as both fingers stopped touching it, which also accepted a cube still loosely held. `ModoPickPlace-v1` adds the 3 cm opening rule; `v0` stays registered unchanged so 0.8.0 results can be reproduced. The pick-and-place benchmark protocol `pick_place_v1` uses `v1`, stops both the physics and the imagined rollout at the first success, and ranks policies by success rate. Results from 0.8.0 (runs 70 and 74) used progress only over a fixed 100 steps and are exploratory.
