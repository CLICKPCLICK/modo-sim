# ModoPushTContact-v0: first local checks

All runs on a local CPU at the commit of this branch, start states from the dev split (200000 onwards).

| File | What it is | Result |
| --- | --- | --- |
| `expert_eval_ModoPushTContact-v0_dev50.json` | `scripts/eval_expert.py ModoPushTContact-v0 200000 50`: scripted expert, 50 start states, at most 300 steps | success 0.96 (48 of 50), mean final coverage 0.963, median 136.5 steps when solved |
| `expert_eval_ModoPushT-v0_dev50.json` | the same on `ModoPushT-v0` | success 0.98 (49 of 50), mean final coverage 0.965, median 141 steps when solved |
| `chaos_ModoPushTContact-v0_expert0_dev20.json` | `benchmarks/chaos_map.py --env-id ModoPushTContact-v0 --expert-eps 0 --seeds 20 --copies 8 --split dev` (horizon 150) | success flips on 9 of 20 start states (flip rate 0.45); coverage spread mean 0.065, median 0.057; spread above 0.1 on 3 of 20 |
| `chaos_ModoPushT-v0_expert0_dev20.json` | the same on `ModoPushT-v0` | flip rate 0.50 (10 of 20); coverage spread mean 0.050, median 0.052; spread above 0.1 on 1 of 20 |

Reading: on 20 start states the flip rates differ by one start state, which is within noise. The richer contact model makes final coverage somewhat more sensitive to sub-millimetre start changes (mean spread 0.065 against 0.050), and the expert solves it about as often. In `chaos_map.py` the scripted planner plans on its own copy of the standard Push-T scene (that is how `make_policy` builds it), so on the contact scene it plans with the older contact model; the expert evaluation above uses `PushTExpert` on the contact scene itself.

These are preliminary checks on 20 and 50 start states with one policy, not benchmark results.
