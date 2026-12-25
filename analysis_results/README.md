# Action sensitivity: first numbers

`benchmarks/action_sensitivity.py --world-model kit --seeds 5` (local CPU, dev start states 200000-200004,
horizon 150, perturbations applied for 5 steps, moments where the block moves at least 2 mm in physics over
those 5 steps, up to 8 per episode). File: `action_sensitivity_kit_dev5.json`. Reference world model: the
Fidelity Kit's `world_model/wm.pt`.

Effect = distance between the final block pose with perturbed and with recorded actions (position in cm, plus
5 cm per radian of yaw). Sensitivity = mean world-model effect / mean physics-oracle effect on the same moments.

| Family | Moments | Rotate 90°: model / physics (cm) | Sensitivity | Zero action: model / physics (cm) | Sensitivity |
| --- | --- | --- | --- | --- | --- |
| Diffusion Policy (steps 20k, 90k) | 80 | 2.47 / 2.25 | 1.10 | 2.20 / 2.00 | 1.10 |
| Scripted planner (noise 0, 0.5) | 80 | 2.08 / 1.93 | 1.08 | 1.87 / 1.72 | 1.09 |
| Random | 16 | 1.28 / 1.17 | 1.09 | 1.11 / 1.07 | 1.04 |
| All | 176 | 2.19 / 2.01 | 1.09 | 1.95 / 1.79 | 1.09 |

The physics oracle gives exactly 1.00 for every family (checked with `--world-model oracle`).

Reading: the reference world model does not ignore actions. Over 5 steps it moves the block about 9% more in
response to a changed action than physics does, and the ratio is nearly the same for every family (1.04 to
1.10). Over this short horizon, action sensitivity does not explain why this model rates policy families
differently: its family bias must come from longer rollouts or from states it rarely saw. One world model,
5 start states, 176 moments: preliminary.
