# Outside world models

Scripts here score world models from other groups in the setting they were trained in, so Modo's
policy-ranking test is not tied to its own MuJoCo tasks.

| Script | World models | Environment | Licence of the outside code |
|---|---|---|---|
| `jepa_wms_pusht.py` | DINO-WM and JEPA-WM for Push-T ([facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms)) | pymunk Push-T, from the same repository | CC BY-NC 4.0 |

The outside code and weights are downloaded from their own sources when you run a script; nothing from them
is copied into Modo. Check their licence before you use the results commercially.

How `jepa_wms_pusht.py` works: the release has no Push-T state read-out, so `readout` trains a small one on the
model's DINOv2 patch features. `track` runs seven state-based policies (a sampling planner at four noise levels, a
policy that drives at the block, random, hold) in the real env and inside the world model, and reports Spearman
and MMRV between the two rankings. A read-out oracle (real env, but the policy sees the read-out of the real
frame) separates the read-out's error from the world model's. The script's docstring lists the commands.
