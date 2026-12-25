# Do results change with the MuJoCo version? (issue #60)

`scripts/mujoco_version_check.py` installs each MuJoCo version into its own folder and runs the same physics
rollouts in a fresh process with that version: three Fidelity Kit Diffusion Policy checkpoints (10k, 50k and 100k
training steps), 10 start states from 200000, horizon 150, the matched (v0.1) protocol. The raw numbers are in
`mujoco_versions.json`. The reference is 4.2.0, the version the `bench` extra pins.

    python scripts/mujoco_version_check.py --versions 3.2.7 3.3.7 3.10.0 3.17.0 4.0.1 4.2.0 \
        --out analysis_results/mujoco_versions.json

Run on CPU (Linux, Python 3.13). MuJoCo 3.1.6 has no wheel for Python 3.13 and was skipped.

## Mean final coverage over the 10 start states

| MuJoCo | DP 10k | DP 50k | DP 100k | ranking |
| --- | --- | --- | --- | --- |
| 3.2.7 | 0.665 | 0.895 | 0.902 | 10k < 50k < 100k |
| 3.3.7 | 0.716 | 0.864 | 0.880 | 10k < 50k < 100k |
| 3.10.0 | 0.701 | 0.866 | 0.920 | 10k < 50k < 100k |
| 3.17.0 | 0.602 | 0.818 | 0.863 | 10k < 50k < 100k |
| 4.0.1 | 0.694 | 0.877 | 0.906 | 10k < 50k < 100k |
| 4.2.0 (reference) | 0.687 | 0.877 | 0.906 | 10k < 50k < 100k |

## Largest difference on one start state, from 4.2.0

| MuJoCo | DP 10k | DP 50k | DP 100k |
| --- | --- | --- | --- |
| 3.2.7 | 0.548 | 0.117 | 0.179 |
| 3.3.7 | 0.246 | 0.197 | 0.185 |
| 3.10.0 | 0.453 | 0.373 | 0.125 |
| 3.17.0 | 0.582 | 0.527 | 0.237 |
| 4.0.1 | 0.061 | 0.002 | 0.000 |

## What this shows

- Single episodes are not reproducible across MuJoCo 3.x versions. A small change in the solver changes a contact,
  the policy reacts to a different state, and the episode ends elsewhere: one start state moved by up to 0.58
  coverage. Within 4.x the episodes nearly match (4.0.1 vs 4.2.0: one start state of DP 10k differs by 0.061, the
  rest by at most 0.002).
- Means over 10 start states move less (by up to 0.085 for DP 10k, 3.17.0 vs 4.2.0) and the ranking of the three
  policies is the same in every version tested.
- So per-episode numbers, cached physics rollouts and benchmark scores should only be compared within one MuJoCo
  version; this is why the `bench` extra pins 4.2.0 and `tests/test_golden_physics.py` guards the physics.
  This check has 3 policies and 10 start states, so it does not show that close rankings (for example the
  near-tied checkpoints of the GPU track) survive a version change.

Note: `mujoco/__init__.py` extends its package path, which would also load Python files from the MuJoCo installed
in site-packages. The script turns this off so each run uses only the version under test, and records the package
path it loaded in the JSON.
